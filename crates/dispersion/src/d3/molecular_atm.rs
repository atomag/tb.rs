// SPDX-License-Identifier: LGPL-3.0-or-later
//! Molecular specialization of simple-dftd3 v1.2.1 damping/atm.f90,
//! commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d.
//!
//! For one origin translation only distinct `i > j > k` triplets survive. All pair
//! data lives in a flat lower-triangular CSR list (row `i` holds the sorted
//! neighbours `j < i` inside the cutoff): `r2`, pair damping power
//! `(r0ab / rab)^((alp + 2) / 3)`, `w = sqrt|c6ab| / rab^5`, plus `ir2 = 1 / r2`
//! and `[dc6_ij / c6, dc6_ji / c6]` when gradients are requested.
//!
//! Each task maintains a single L1-resident `pos_in_row: Vec<i32>` table mapping
//! atom `k` to its position `m` in the active row segment of `i` (`-1` if absent).
//! Because the CSR is strictly lower-triangular (`k < j` for every entry in row `j`),
//! checking `pos_in_row[k] >= 0` while scanning row `j` finds every valid triangle
//! `(i, j, k)` in O(1) without two-pointer intersection or heap gather/scatter.
//! Passing triangles are evaluated in fixed 8-lane stack micro-batches (`[Real; 8]`)
//! via inline SIMD-friendly kernels (no sqrt, no pow, one division per triangle).
//!
//! Forces are accumulated as scalars per edge (`g_xy = f_xy v_xy`) in L1-resident
//! row accumulators (with row-local `dx = pos[k] - pos[i]` preloaded once per row
//! segment so the inner loop performs zero random `pos[k]` lookups); the virial
//! follows in O(N) from the reduced gradient, `sigma = sum_a g_a (x_a - x_0)^T`.
//!
//! Determinism: the CSR build, the task boundaries (cumulative row-`j` scan work,
//! at most 256 tasks) and the ordered task reduction depend only on the input, never
//! on the worker count, so results are bitwise identical for any thread budget.
use super::{
    atm::{self, F64x2, LANE},
    execution::{self, Execution},
    model::D3Model,
    Result,
};
use mctc::{env::Real, io::Structure};
use std::ops::Range;

const RS9: Real = 4.0 / 3.0;
/// Below this scan work one task bypasses the pool.
const MIN_TASK_WORK: usize = 8_192;
const MAX_TASKS: usize = 256;
/// Upper bound on private per-task result storage (reals) for large molecules.
const SCRATCH_BUDGET: usize = 1 << 24;
/// Atoms reduced per parallel reduction chunk.
const REDUCE_CHUNK: usize = 4096;

pub(super) struct AtmResult {
    pub(super) energies: Vec<Real>,
    pub(super) dedcn: Vec<Real>,
    pub(super) gradient: Vec<[Real; 3]>,
    pub(super) sigma: [[Real; 3]; 3],
}

impl AtmResult {
    fn zero<const G: bool>(n: usize) -> Self {
        Self {
            energies: vec![0.0; n],
            dedcn: vec![0.0; if G { n } else { 0 }],
            gradient: vec![[0.0; 3]; if G { n } else { 0 }],
            sigma: [[0.0; 3]; 3],
        }
    }
}

/// Lower-triangular CSR pair list with packed per-edge payloads.
/// `nbr` stays separate (4 B/edge) so rejected `pos_in_row` lookups never load
/// floating-point edge payloads.
struct Csr {
    offsets: Vec<usize>,
    nbr: Vec<u32>,
    /// Energy-only packed edge data: `[r2, power, w = sqrt|c6| / r^5]`.
    edges_e: Vec<[Real; 3]>,
    /// Gradient packed edge data: `[r2, power, w = sqrt|c6| / r^5, ir2 = 1 / r2]`.
    edges_g: Vec<[Real; 4]>,
    /// `[dc6[i*n + j] / c6, dc6[j*n + i] / c6]` for edge `(i, j)` (gradient only).
    dlog: Vec<[Real; 2]>,
    /// True when every edge's `power` and `w` keep all triple products strictly normal.
    safe_fast: bool,
    max_row: usize,
}

#[derive(Default)]
struct Block {
    counts: Vec<usize>,
    nbr: Vec<u32>,
    edges_e: Vec<[Real; 3]>,
    edges_g: Vec<[Real; 4]>,
    dlog: Vec<[Real; 2]>,
    safe_fast: bool,
}

#[allow(clippy::too_many_arguments)]
fn build_rows<const G: bool>(
    rows: Range<usize>,
    mol: &Structure,
    model: &D3Model,
    c6: &[Real],
    dc6: &[Real],
    cutoff2: Real,
    third: Real,
) -> Block {
    let n = mol.natoms;
    let mut block = Block {
        safe_fast: true,
        ..Block::default()
    };
    for i in rows {
        let pi = mol.positions[i];
        let start = block.nbr.len();
        for (j, pj) in mol.positions[..i].iter().enumerate() {
            let x = pj.x - pi.x;
            let y = pj.y - pi.y;
            let z = pj.z - pi.z;
            let rr = x * x + y * y + z * z;
            if rr > cutoff2 || rr < Real::EPSILON {
                continue;
            }
            let ir2 = 1.0 / rr;
            let ir = ir2.sqrt();
            let ir5 = ir2 * ir2 * ir;
            let power = atm::pair_power(RS9 * model.vdw_radius(j, i) * ir, third);
            let value = c6[i * n + j];
            let w = value.abs().sqrt() * ir5;
            // Tight normal-range bounds guarantee `h <= 1e151`, `p <= 1e240`, and
            // `w_ij * w_ik * w_jk in [1e-60, 1e60]`, so `(c9_e * w_p) * f` never
            // overflows or underflows on the fast path.
            block.safe_fast &= rr <= 1e50
                && (1e-80..=1e80).contains(&power)
                && (w == 0.0 || (1e-20..=1e20).contains(&w));
            block.nbr.push(j as u32);
            if G {
                block.edges_g.push([rr, power, w, ir2]);
                block
                    .dlog
                    .push(atm::pair_dlog(value, dc6[i * n + j], dc6[j * n + i]));
            } else {
                block.edges_e.push([rr, power, w]);
            }
        }
        block.counts.push(block.nbr.len() - start);
    }
    block
}

impl Csr {
    #[allow(clippy::too_many_arguments)]
    fn new<const G: bool>(
        mol: &Structure,
        model: &D3Model,
        c6: &[Real],
        dc6: &[Real],
        cutoff: Real,
        third: Real,
        execution: &Execution,
    ) -> Result<Self> {
        let n = mol.natoms;
        // Balanced triangular row blocks, independent of the worker count.
        let mut ranges = execution::pair_row_ranges(n);
        ranges.sort_by_key(|r| r.start);
        let blocks = execution.map(ranges.len(), |b| {
            build_rows::<G>(
                ranges[b].clone(),
                mol,
                model,
                c6,
                dc6,
                cutoff * cutoff,
                third,
            )
        })?;
        let edges: usize = blocks.iter().map(|b| b.nbr.len()).sum();
        let mut csr = Self {
            offsets: Vec::with_capacity(n + 1),
            nbr: Vec::with_capacity(edges),
            edges_e: Vec::with_capacity(if G { 0 } else { edges }),
            edges_g: Vec::with_capacity(if G { edges } else { 0 }),
            dlog: Vec::with_capacity(if G { edges } else { 0 }),
            safe_fast: true,
            max_row: 0,
        };
        csr.offsets.push(0);
        for block in &blocks {
            for &count in &block.counts {
                csr.offsets.push(csr.offsets[csr.offsets.len() - 1] + count);
                csr.max_row = csr.max_row.max(count);
            }
            csr.nbr.extend_from_slice(&block.nbr);
            csr.edges_e.extend_from_slice(&block.edges_e);
            csr.edges_g.extend_from_slice(&block.edges_g);
            csr.dlog.extend_from_slice(&block.dlog);
            csr.safe_fast &= block.safe_fast;
        }
        Ok(csr)
    }

    /// Scan work of edge `e = (i, j)`: edge overhead plus length of row `j`.
    #[inline]
    fn edge_work(&self, i: usize, e: usize) -> usize {
        let j = self.nbr[e] as usize;
        let below = e - self.offsets[i];
        let row_j = self.offsets[j + 1] - self.offsets[j];
        if below == 0 || row_j == 0 {
            1
        } else {
            1 + row_j
        }
    }

    /// Contiguous CSR edge ranges of near-equal scan work. Boundaries depend
    /// only on the geometry, never on the worker count. Empty if no triangle can exist.
    fn tasks(&self, stride: usize) -> Vec<Range<usize>> {
        let n = self.offsets.len() - 1;
        let (mut total, mut triangles) = (0usize, false);
        for i in 0..n {
            for e in self.offsets[i]..self.offsets[i + 1] {
                let w = self.edge_work(i, e);
                total += w;
                triangles |= w > 1;
            }
        }
        if !triangles {
            return Vec::new();
        }
        let ntasks = (total / MIN_TASK_WORK)
            .clamp(1, MAX_TASKS)
            .min((SCRATCH_BUDGET / stride).max(16));
        let target = total.div_ceil(ntasks).max(1);
        let mut tasks = Vec::with_capacity(ntasks + 1);
        let (mut begin, mut work) = (0, 0);
        for i in 0..n {
            for e in self.offsets[i]..self.offsets[i + 1] {
                work += self.edge_work(i, e);
                if work >= target {
                    tasks.push(begin..e + 1);
                    begin = e + 1;
                    work = 0;
                }
            }
        }
        let edges = self.nbr.len();
        if begin < edges {
            tasks.push(begin..edges);
        }
        tasks
    }
}

struct Context<'a> {
    s9: Real,
    exponent: Real,
    third: Real,
    mol: &'a Structure,
    model: &'a D3Model,
    c6: &'a [Real],
    csr: &'a Csr,
}

/// Packed L1-resident per-slot row accumulator for `G = true` (one cache line per slot).
#[derive(Clone, Copy, Default)]
struct RowAccG {
    dx: [Real; 3],
    energy: Real,
    dedcn: Real,
    force_ik: Real,
    grad: [Real; 3],
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flush_energy_8(
    r2_ij: Real,
    c9_e: Real,
    six_p_ij: Real,
    r2_ik: &[Real; LANE],
    r2_jk: &[Real; LANE],
    pow_p: &[Real; LANE],
    w_p: &[Real; LANE],
    m_idx: &[u32; LANE],
    energy_ij: &mut Real,
    energy_k: &mut [Real],
) {
    let out_e = atm::eval_mol_energy_8(r2_ij, c9_e, six_p_ij, r2_ik, r2_jk, pow_p, w_p);
    let mut e_sum = *energy_ij;
    for t in 0..LANE {
        let triple = out_e[t];
        e_sum += triple;
        energy_k[m_idx[t] as usize] += triple;
    }
    *energy_ij = e_sum;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flush_energy_tail(
    cnt: usize,
    r2_ij: Real,
    c9_e: Real,
    six_p_ij: Real,
    b_r2_ik: &[Real; LANE],
    b_r2_jk: &[Real; LANE],
    b_pow: &[Real; LANE],
    b_w: &[Real; LANE],
    b_m: &[u32; LANE],
    energy_ij: &mut Real,
    energy_k: &mut [Real],
) {
    let mut e_sum = *energy_ij;
    let mut off = 0;
    if cnt >= 2 {
        let va = F64x2::splat(r2_ij);
        let v83a = F64x2::splat((8.0 / 3.0) * r2_ij);
        let vc9e = F64x2::splat(c9_e);
        let vsixp = F64x2::splat(six_p_ij);
        let v1 = F64x2::splat(1.0);
        while off + 2 <= cnt {
            let mut out = [0.0; 2];
            atm::eval_mol_energy_v2(
                va,
                v83a,
                vc9e,
                vsixp,
                v1,
                F64x2::load(b_r2_ik[off..off + 2].try_into().unwrap()),
                F64x2::load(b_r2_jk[off..off + 2].try_into().unwrap()),
                F64x2::load(b_pow[off..off + 2].try_into().unwrap()),
                F64x2::load(b_w[off..off + 2].try_into().unwrap()),
            )
            .store(&mut out);
            e_sum += out[0] + out[1];
            energy_k[b_m[off] as usize] += out[0];
            energy_k[b_m[off + 1] as usize] += out[1];
            off += 2;
        }
    }
    if off < cnt {
        let triple = atm::eval_mol_energy_1(
            r2_ij,
            c9_e,
            six_p_ij,
            b_r2_ik[off],
            b_r2_jk[off],
            b_pow[off],
            b_w[off],
        );
        e_sum += triple;
        energy_k[b_m[off] as usize] += triple;
    }
    *energy_ij = e_sum;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn scatter_grad_one(
    triple: Real,
    f_ij_t: Real,
    f_ik_t: Real,
    f_jk_t: Real,
    m: usize,
    idx: usize,
    vij: [Real; 3],
    dlog_j: &[[Real; 2]],
    e_sum: &mut Real,
    fij_sum: &mut Real,
    dj_sum: &mut Real,
    gj: &mut [Real; 3],
    row_acc: &mut [RowAccG],
) {
    *e_sum += triple;
    *fij_sum += f_ij_t;
    let acc = &mut row_acc[m];
    acc.energy += triple;
    acc.force_ik += f_ik_t;
    let gx = f_jk_t * (acc.dx[0] - vij[0]);
    let gy = f_jk_t * (acc.dx[1] - vij[1]);
    let gz = f_jk_t * (acc.dx[2] - vij[2]);
    gj[0] -= gx;
    gj[1] -= gy;
    gj[2] -= gz;
    acc.grad[0] += gx;
    acc.grad[1] += gy;
    acc.grad[2] += gz;
    let [d_ij, d_ji] = dlog_j[idx];
    *dj_sum += triple * d_ij;
    acc.dedcn += triple * d_ji;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flush_grad_8(
    r2_ij: Real,
    ir2_ij: Real,
    exponent: Real,
    c9_e: Real,
    power_ij: Real,
    vij: [Real; 3],
    r2_ik: &[Real; LANE],
    r2_jk: &[Real; LANE],
    ir2_ik: &[Real; LANE],
    ir2_jk: &[Real; LANE],
    pow_p: &[Real; LANE],
    w_p: &[Real; LANE],
    m_idx: &[u32; LANE],
    idx_j: &[u32; LANE],
    dlog_j: &[[Real; 2]],
    energy_ij: &mut Real,
    f_ij: &mut Real,
    dedcn_j: &mut Real,
    grad_j: &mut [Real; 3],
    row_acc: &mut [RowAccG],
) {
    let (out_e, out_fij, out_fik, out_fjk) = atm::eval_mol_grad_8(
        r2_ij, ir2_ij, exponent, c9_e, power_ij, r2_ik, r2_jk, ir2_ik, ir2_jk, pow_p, w_p,
    );
    let mut e_sum = *energy_ij;
    let mut fij_sum = *f_ij;
    let mut dj_sum = *dedcn_j;
    let mut gj = *grad_j;
    for t in 0..LANE {
        scatter_grad_one(
            out_e[t],
            out_fij[t],
            out_fik[t],
            out_fjk[t],
            m_idx[t] as usize,
            idx_j[t] as usize,
            vij,
            dlog_j,
            &mut e_sum,
            &mut fij_sum,
            &mut dj_sum,
            &mut gj,
            row_acc,
        );
    }
    *energy_ij = e_sum;
    *f_ij = fij_sum;
    *dedcn_j = dj_sum;
    *grad_j = gj;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn flush_grad_tail(
    cnt: usize,
    r2_ij: Real,
    ir2_ij: Real,
    exponent: Real,
    c9_e: Real,
    power_ij: Real,
    vij: [Real; 3],
    b_r2_ik: &[Real; LANE],
    b_r2_jk: &[Real; LANE],
    b_ir2_ik: &[Real; LANE],
    b_ir2_jk: &[Real; LANE],
    b_pow: &[Real; LANE],
    b_w: &[Real; LANE],
    b_m: &[u32; LANE],
    b_idx: &[u32; LANE],
    dlog_j: &[[Real; 2]],
    energy_ij: &mut Real,
    f_ij: &mut Real,
    dedcn_j: &mut Real,
    grad_j: &mut [Real; 3],
    row_acc: &mut [RowAccG],
) {
    let mut e_sum = *energy_ij;
    let mut fij_sum = *f_ij;
    let mut dj_sum = *dedcn_j;
    let mut gj = *grad_j;
    let mut off = 0;
    if cnt >= 2 {
        let va = F64x2::splat(r2_ij);
        let v2a = F64x2::splat(r2_ij + r2_ij);
        let v83a = F64x2::splat((8.0 / 3.0) * r2_ij);
        let vir2a = F64x2::splat(ir2_ij);
        let vexp = F64x2::splat(exponent);
        let vc9e = F64x2::splat(c9_e);
        let vpij = F64x2::splat(power_ij);
        let v1 = F64x2::splat(1.0);
        let v6 = F64x2::splat(6.0);
        let vn15 = F64x2::splat(-1.5);
        let vn2 = F64x2::splat(-2.0);
        while off + 2 <= cnt {
            let (ve, vfij, vfik, vfjk) = atm::eval_mol_grad_v2(
                va,
                v2a,
                v83a,
                vir2a,
                vexp,
                vc9e,
                vpij,
                v1,
                v6,
                vn15,
                vn2,
                F64x2::load(b_r2_ik[off..off + 2].try_into().unwrap()),
                F64x2::load(b_r2_jk[off..off + 2].try_into().unwrap()),
                F64x2::load(b_ir2_ik[off..off + 2].try_into().unwrap()),
                F64x2::load(b_ir2_jk[off..off + 2].try_into().unwrap()),
                F64x2::load(b_pow[off..off + 2].try_into().unwrap()),
                F64x2::load(b_w[off..off + 2].try_into().unwrap()),
            );
            let (mut eo, mut fijo, mut fiko, mut fjko) = ([0.0; 2], [0.0; 2], [0.0; 2], [0.0; 2]);
            ve.store(&mut eo);
            vfij.store(&mut fijo);
            vfik.store(&mut fiko);
            vfjk.store(&mut fjko);
            for k in 0..2 {
                scatter_grad_one(
                    eo[k],
                    fijo[k],
                    fiko[k],
                    fjko[k],
                    b_m[off + k] as usize,
                    b_idx[off + k] as usize,
                    vij,
                    dlog_j,
                    &mut e_sum,
                    &mut fij_sum,
                    &mut dj_sum,
                    &mut gj,
                    row_acc,
                );
            }
            off += 2;
        }
    }
    if off < cnt {
        let (e, fij, fik, fjk) = atm::eval_mol_grad_1(
            r2_ij,
            ir2_ij,
            exponent,
            c9_e,
            power_ij,
            b_r2_ik[off],
            b_r2_jk[off],
            b_ir2_ik[off],
            b_ir2_jk[off],
            b_pow[off],
            b_w[off],
        );
        scatter_grad_one(
            e,
            fij,
            fik,
            fjk,
            b_m[off] as usize,
            b_idx[off] as usize,
            vij,
            dlog_j,
            &mut e_sum,
            &mut fij_sum,
            &mut dj_sum,
            &mut gj,
            row_acc,
        );
    }
    *energy_ij = e_sum;
    *f_ij = fij_sum;
    *dedcn_j = dj_sum;
    *grad_j = gj;
}

/// Cold scalar fallback for extreme custom exponents or out-of-range edge weights
/// where the factored product could overflow or underflow prematurely.
#[allow(clippy::too_many_arguments)]
fn evaluate_edge_fallback<const G: bool>(
    ctx: &Context,
    i: usize,
    j: usize,
    e: usize,
    row_start: usize,
    active_k: usize,
    j_start: usize,
    j_end: usize,
    vij: [Real; 3],
    pos_in_row: &[i32],
    energy_k: &mut [Real],
    row_acc: &mut [RowAccG],
) -> (Real, Real, Real, [Real; 3]) {
    let Context {
        s9,
        exponent,
        third,
        mol,
        model,
        c6,
        csr,
    } = *ctx;
    let n = mol.natoms;
    let a = if G {
        csr.edges_g[e][0]
    } else {
        csr.edges_e[e][0]
    };
    let ir2_ij = 1.0 / a;
    let ir_ij = ir2_ij.sqrt();
    let two_a = a + a;
    let eight_thirds_a = (8.0 / 3.0) * a;
    let c6_ij = c6[i * n + j];
    let r0_ij = RS9 * model.vdw_radius(j, i);
    let (mut energy_ij, mut f_ij, mut dedcn_j, mut grad_j) = (0.0, 0.0, 0.0, [0.0; 3]);
    let nbr_j = &csr.nbr[j_start..j_end];
    for (idx, &k_u32) in nbr_j.iter().enumerate() {
        let m = pos_in_row[k_u32 as usize];
        if m < 0 {
            continue;
        }
        let mu = m as usize;
        debug_assert!(mu < active_k);
        let k = k_u32 as usize;
        let ik = row_start + mu;
        let jk = j_start + idx;
        let b = if G {
            csr.edges_g[ik][0]
        } else {
            csr.edges_e[ik][0]
        };
        let c = if G {
            csr.edges_g[jk][0]
        } else {
            csr.edges_e[jk][0]
        };
        let r0 = r0_ij * (RS9 * model.vdw_radius(k, i)) * (RS9 * model.vdw_radius(k, j));
        let p = atm::combined_power(a, b, c, r0, third).min(atm::POWER_LIMIT);
        let f = 1.0 / (1.0 + 6.0 * p);
        let ir2_ik = 1.0 / b;
        let ir2_jk = 1.0 / c;
        let tr = ir_ij * ir2_ik.sqrt() * ir2_jk.sqrt();
        let t2 = tr * tr;
        let t5 = t2 * t2 * tr;
        let c9 = -s9 * (c6_ij * c6[i * n + k] * c6[j * n + k]).abs().sqrt();
        let u = b + c - a;
        let v = a + c - b;
        let w = a + b - c;
        let pp = u * v * w;
        let h = pp + eight_thirds_a * (b * c);
        let ct38 = (0.375 * c9) * f * t5;
        let triple = ct38 * h;
        energy_ij += triple;
        if G {
            let k_fac = -2.0 * ct38;
            let m_val = (exponent * (p * f) - 1.5) * h - pp;
            f_ij += k_fac * (two_a * u - v * w + ir2_ij * m_val);
            let f_ik = k_fac * ((b + b) * v - u * w + ir2_ik * m_val);
            let f_jk = k_fac * ((c + c) * w - u * v + ir2_jk * m_val);
            let acc = &mut row_acc[mu];
            acc.energy += triple;
            acc.force_ik += f_ik;
            let gx = f_jk * (acc.dx[0] - vij[0]);
            let gy = f_jk * (acc.dx[1] - vij[1]);
            let gz = f_jk * (acc.dx[2] - vij[2]);
            grad_j[0] -= gx;
            grad_j[1] -= gy;
            grad_j[2] -= gz;
            acc.grad[0] += gx;
            acc.grad[1] += gy;
            acc.grad[2] += gz;
            let [d_ij, d_ji] = csr.dlog[jk];
            dedcn_j += triple * d_ij;
            acc.dedcn += triple * d_ji;
        } else {
            energy_k[mu] += triple;
        }
    }
    (energy_ij, f_ij, dedcn_j, grad_j)
}

#[inline(never)]
fn evaluate_task<const G: bool, const SAFE: bool>(
    ctx: &Context,
    edges: Range<usize>,
    out: &mut [Real],
) {
    let Context {
        s9,
        exponent,
        mol,
        csr,
        ..
    } = *ctx;
    let n = mol.natoms;
    let (out_energy, rest) = out.split_at_mut(n);
    let (out_dedcn, rest) = rest.split_at_mut(if G { n } else { 0 });
    let out_gradient = rest[..if G { 3 * n } else { 0 }].as_chunks_mut::<3>().0;
    let pos = &mol.positions;

    // L1-resident atom -> row-slot map (-1 when absent from the active row segment).
    let mut pos_in_row = vec![-1i32; n];
    let mut energy_k = vec![0.0; if G { 0 } else { csr.max_row }];
    let mut row_acc_g = vec![RowAccG::default(); if G { csr.max_row } else { 0 }];

    let mut e = edges.start;
    let mut i = csr.offsets.partition_point(|&o| o <= e) - 1;
    while e < edges.end {
        while csr.offsets[i + 1] <= e {
            i += 1;
        }
        let row_start = csr.offsets[i];
        let seg_end = csr.offsets[i + 1].min(edges.end);
        // Any k < j for j = row[below] with below < seg_end - row_start has
        // m < below <= seg_end - row_start - 1 = active_k.
        let active_k = (seg_end - row_start).saturating_sub(1);
        if active_k == 0 {
            e = seg_end;
            continue;
        }
        let row = &csr.nbr[row_start..row_start + active_k];
        let pi = pos[i];
        for (m, &k_u32) in row.iter().enumerate() {
            let k = k_u32 as usize;
            pos_in_row[k] = m as i32;
            if G {
                let pk = pos[k];
                row_acc_g[m].dx = [pk.x - pi.x, pk.y - pi.y, pk.z - pi.z];
            }
        }

        let (mut energy_i, mut dedcn_i, mut grad_i) = (0.0, 0.0, [0.0; 3]);
        for e in e..seg_end {
            let below = e - row_start;
            let j = csr.nbr[e] as usize;
            let j_start = csr.offsets[j];
            let j_end = csr.offsets[j + 1];
            if below == 0 || j_start == j_end {
                continue;
            }
            if !SAFE {
                let vij = if G {
                    let pj = pos[j];
                    [pj.x - pi.x, pj.y - pi.y, pj.z - pi.z]
                } else {
                    [0.0; 3]
                };
                let (energy_ij, f_ij, dedcn_j, grad_j) = evaluate_edge_fallback::<G>(
                    ctx,
                    i,
                    j,
                    e,
                    row_start,
                    active_k,
                    j_start,
                    j_end,
                    vij,
                    &pos_in_row,
                    &mut energy_k,
                    &mut row_acc_g,
                );
                if G {
                    let [d_ij, d_ji] = csr.dlog[e];
                    out_dedcn[j] -= 0.5 * (energy_ij * d_ji + dedcn_j);
                    dedcn_i += energy_ij * d_ij;
                    let acc = &mut out_gradient[j];
                    for c in 0..3 {
                        let g = f_ij * vij[c];
                        acc[c] += g + grad_j[c];
                        grad_i[c] -= g;
                    }
                }
                energy_i += energy_ij;
                out_energy[j] -= energy_ij / 3.0;
                continue;
            }

            let nbr_j = &csr.nbr[j_start..j_end];
            if G {
                let [r2_ij, power_ij, w_ij, ir2_ij] = csr.edges_g[e];
                let c9_e = (0.375 * -s9) * w_ij;
                if c9_e == 0.0 {
                    continue;
                }
                let pj = pos[j];
                let vij = [pj.x - pi.x, pj.y - pi.y, pj.z - pi.z];
                let row_edges = &csr.edges_g[row_start..row_start + active_k];
                let edges_j = &csr.edges_g[j_start..j_end];
                let dlog_j = &csr.dlog[j_start..j_end];
                let mut b_r2_ik = [0.0; LANE];
                let mut b_r2_jk = [0.0; LANE];
                let mut b_ir2_ik = [0.0; LANE];
                let mut b_ir2_jk = [0.0; LANE];
                let mut b_pow = [0.0; LANE];
                let mut b_w = [0.0; LANE];
                let mut b_m = [0u32; LANE];
                let mut b_idx = [0u32; LANE];
                let mut cnt = 0usize;
                let (mut energy_ij, mut f_ij, mut dedcn_j, mut grad_j) = (0.0, 0.0, 0.0, [0.0; 3]);
                for (idx, (&k_u32, &e_jk)) in nbr_j.iter().zip(edges_j).enumerate() {
                    let m = pos_in_row[k_u32 as usize];
                    if m < 0 {
                        continue;
                    }
                    let mu = m as usize;
                    let e_ik = row_edges[mu];
                    b_r2_ik[cnt] = e_ik[0];
                    b_r2_jk[cnt] = e_jk[0];
                    b_pow[cnt] = e_ik[1] * e_jk[1];
                    b_w[cnt] = e_ik[2] * e_jk[2];
                    b_ir2_ik[cnt] = e_ik[3];
                    b_ir2_jk[cnt] = e_jk[3];
                    b_m[cnt] = m as u32;
                    b_idx[cnt] = idx as u32;
                    cnt += 1;
                    if cnt == LANE {
                        flush_grad_8(
                            r2_ij,
                            ir2_ij,
                            exponent,
                            c9_e,
                            power_ij,
                            vij,
                            &b_r2_ik,
                            &b_r2_jk,
                            &b_ir2_ik,
                            &b_ir2_jk,
                            &b_pow,
                            &b_w,
                            &b_m,
                            &b_idx,
                            dlog_j,
                            &mut energy_ij,
                            &mut f_ij,
                            &mut dedcn_j,
                            &mut grad_j,
                            &mut row_acc_g[..active_k],
                        );
                        cnt = 0;
                    }
                }
                if cnt > 0 {
                    flush_grad_tail(
                        cnt,
                        r2_ij,
                        ir2_ij,
                        exponent,
                        c9_e,
                        power_ij,
                        vij,
                        &b_r2_ik,
                        &b_r2_jk,
                        &b_ir2_ik,
                        &b_ir2_jk,
                        &b_pow,
                        &b_w,
                        &b_m,
                        &b_idx,
                        dlog_j,
                        &mut energy_ij,
                        &mut f_ij,
                        &mut dedcn_j,
                        &mut grad_j,
                        &mut row_acc_g[..active_k],
                    );
                }
                let [d_ij, d_ji] = csr.dlog[e];
                out_dedcn[j] -= 0.5 * (energy_ij * d_ji + dedcn_j);
                dedcn_i += energy_ij * d_ij;
                let acc = &mut out_gradient[j];
                for c in 0..3 {
                    let g = f_ij * vij[c];
                    acc[c] += g + grad_j[c];
                    grad_i[c] -= g;
                }
                energy_i += energy_ij;
                out_energy[j] -= energy_ij / 3.0;
            } else {
                let [r2_ij, power_ij, w_ij] = csr.edges_e[e];
                let c9_e = (0.375 * -s9) * w_ij;
                if c9_e == 0.0 {
                    continue;
                }
                let six_p_ij = 6.0 * power_ij;
                let row_edges = &csr.edges_e[row_start..row_start + active_k];
                let edges_j = &csr.edges_e[j_start..j_end];
                let mut b_r2_ik = [0.0; LANE];
                let mut b_r2_jk = [0.0; LANE];
                let mut b_pow = [0.0; LANE];
                let mut b_w = [0.0; LANE];
                let mut b_m = [0u32; LANE];
                let mut cnt = 0usize;
                let mut energy_ij = 0.0;
                for (&k_u32, &e_jk) in nbr_j.iter().zip(edges_j) {
                    let m = pos_in_row[k_u32 as usize];
                    if m < 0 {
                        continue;
                    }
                    let mu = m as usize;
                    let e_ik = row_edges[mu];
                    b_r2_ik[cnt] = e_ik[0];
                    b_r2_jk[cnt] = e_jk[0];
                    b_pow[cnt] = e_ik[1] * e_jk[1];
                    b_w[cnt] = e_ik[2] * e_jk[2];
                    b_m[cnt] = m as u32;
                    cnt += 1;
                    if cnt == LANE {
                        flush_energy_8(
                            r2_ij,
                            c9_e,
                            six_p_ij,
                            &b_r2_ik,
                            &b_r2_jk,
                            &b_pow,
                            &b_w,
                            &b_m,
                            &mut energy_ij,
                            &mut energy_k[..active_k],
                        );
                        cnt = 0;
                    }
                }
                if cnt > 0 {
                    flush_energy_tail(
                        cnt,
                        r2_ij,
                        c9_e,
                        six_p_ij,
                        &b_r2_ik,
                        &b_r2_jk,
                        &b_pow,
                        &b_w,
                        &b_m,
                        &mut energy_ij,
                        &mut energy_k[..active_k],
                    );
                }
                energy_i += energy_ij;
                out_energy[j] -= energy_ij / 3.0;
            }
        }

        // Flush touched slots of row i and restore `pos_in_row` to -1.
        for (m, &k_u32) in row.iter().enumerate() {
            let k = k_u32 as usize;
            pos_in_row[k] = -1;
            if G {
                let acc = &mut row_acc_g[m];
                let triple = std::mem::take(&mut acc.energy);
                out_energy[k] -= triple / 3.0;
                let [d_ik, d_ki] = csr.dlog[row_start + m];
                out_dedcn[k] -= 0.5 * (triple * d_ki + std::mem::take(&mut acc.dedcn));
                dedcn_i += triple * d_ik;
                let f_ik = std::mem::take(&mut acc.force_ik);
                let v = acc.dx;
                let gk = std::mem::take(&mut acc.grad);
                let out_k = &mut out_gradient[k];
                for c in 0..3 {
                    let g = f_ik * v[c];
                    out_k[c] += g + gk[c];
                    grad_i[c] -= g;
                }
            } else {
                let triple = std::mem::take(&mut energy_k[m]);
                out_energy[k] -= triple / 3.0;
            }
        }
        out_energy[i] -= energy_i / 3.0;
        if G {
            out_dedcn[i] -= 0.5 * dedcn_i;
            for c in 0..3 {
                out_gradient[i][c] += grad_i[c];
            }
        }
        e = seg_end;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate<const G: bool>(
    s9: Real,
    alp: Real,
    mol: &Structure,
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    derivatives: &[Real],
    execution: &Execution,
) -> Result<AtmResult> {
    let n = mol.natoms;
    if s9.abs() < Real::EPSILON || n < 3 {
        return Ok(AtmResult::zero::<G>(n));
    }
    let exponent = alp + 2.0;
    let third = exponent / 3.0;
    let csr = Csr::new::<G>(mol, model, c6, derivatives, cutoff, third, execution)?;
    let used = if G { 5 * n } else { n };
    // A full 128-byte guard separates task packets for any base alignment.
    let stride = used.div_ceil(16) * 16 + 16;
    let tasks = csr.tasks(stride);
    if tasks.is_empty() {
        return Ok(AtmResult::zero::<G>(n));
    }
    let count = tasks.len().checked_mul(stride).ok_or_else(|| {
        super::Error::InvalidInput("molecular D3 ATM scratch size overflow".into())
    })?;
    let mut scratch = vec![0.0; count];
    let ctx = Context {
        s9,
        exponent,
        third,
        mol,
        model,
        c6,
        csr: &csr,
    };
    if csr.safe_fast && (1e-4..=1e4).contains(&s9.abs()) {
        execution.for_each_chunk_mut(&mut scratch, stride, |t, out| {
            evaluate_task::<G, true>(&ctx, tasks[t].clone(), out);
        })?;
    } else {
        execution.for_each_chunk_mut(&mut scratch, stride, |t, out| {
            evaluate_task::<G, false>(&ctx, tasks[t].clone(), out);
        })?;
    }
    // Ordered reduction over tasks, parallel over disjoint atom chunks.
    let mut flat = vec![0.0; used];
    execution.for_each_chunk_mut(&mut flat, REDUCE_CHUNK, |chunk, dst| {
        let range = chunk * REDUCE_CHUNK..chunk * REDUCE_CHUNK + dst.len();
        for part in scratch.chunks_exact(stride) {
            for (d, s) in dst.iter_mut().zip(&part[range.clone()]) {
                *d += s;
            }
        }
    })?;
    let mut result = AtmResult::zero::<G>(n);
    result.energies.copy_from_slice(&flat[..n]);
    if G {
        result.dedcn.copy_from_slice(&flat[n..2 * n]);
        result
            .gradient
            .as_flattened_mut()
            .copy_from_slice(&flat[2 * n..5 * n]);
        // sigma = sum_triangles sum_xy g_xy v_xy^T = sum_a g_a x_a^T; the
        // translation invariance sum_a g_a = 0 allows the x_0 origin shift.
        let origin = mol.positions[0];
        for (g, p) in result.gradient.iter().zip(&mol.positions) {
            let d = [p.x - origin.x, p.y - origin.y, p.z - origin.z];
            for r in 0..3 {
                for c in 0..3 {
                    result.sigma[r][c] += g[r] * d[c];
                }
            }
        }
    }
    Ok(result)
}
