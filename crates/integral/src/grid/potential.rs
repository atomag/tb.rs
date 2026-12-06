//! Pre-contracted McMurchie-Davidson Hermite evaluation of `sum_{mu,nu} D[mu,nu] <mu|1/r_C|nu>`.
//!
//! Shell spherical transforms, density contraction, Horizontal/Hermite `E^{i,j}_t`
//! factors, primitive-pair overlap screening, coincident `(P, p)` merging, and
//! modulo-Laplacian (`d^2/dz^2 = -d^2/dx^2 - d^2/dy^2`) solid-harmonic far-field
//! projections are prepared once before touching any evaluation points.
//!
//! Point tiles (`<= 256` points) loop over unique Gaussian product centers `P`
//! in the outer loop and 4-wide `[f64; 4]` SIMD packets in the inner loop:
//! - Tile AABB culling (`p_min * d_min^2 >= T_cut`) skips near-field primitives
//!   and per-packet branches across the entire 256-point tile, collapsing all
//!   exponent buckets at `P` into one `1 / |P - r|` 2D harmonic contraction.
//! - Near/straddling packets preserve strict per-lane associativity so singleton
//!   and batched calls produce bitwise-identical IEEE-754 results.

use crate::engine::os::MAX_L;
use crate::integrals::effective_coeffs;
use crate::math::am::cart_components_ref;
use crate::math::boys::boys_array4;
use crate::shell::Basis;
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::mem::{size_of, size_of_val};
use std::sync::{Arc, Mutex, OnceLock};
mod expansion;
mod local;
mod solid;
use expansion::{Contribution, GridExpansion};

const MAX_PAIR_ORDER: usize = 2 * MAX_L;
const MAX_HERMITE: usize = (MAX_PAIR_ORDER + 1) * (MAX_PAIR_ORDER + 2) * (MAX_PAIR_ORDER + 3) / 6;
const MAX_TRI: usize = (MAX_PAIR_ORDER + 1) * (MAX_PAIR_ORDER + 2) / 2;
const TILE_PACKETS: usize = 64;
const TILE_POINTS: usize = 4 * TILE_PACKETS;
const MAX_MORTON_POINTS: usize = 2_000_000;
const PRIM_SCREEN_TOL: f64 = 1.0e-16;
const WEIGHT_TRIM_TOL: f64 = 1.0e-17;

fn partition_grid_points(points: &[[f64; 3]], indices: &mut [u64]) {
    if indices.len() <= TILE_POINTS {
        return;
    }
    let mut low = [f64::INFINITY; 3];
    let mut high = [f64::NEG_INFINITY; 3];
    for &index in indices.iter() {
        let point = points[index as u32 as usize];
        for axis in 0..3 {
            low[axis] = low[axis].min(point[axis]);
            high[axis] = high[axis].max(point[axis]);
        }
    }
    let axis = (0..3)
        .max_by(|&a, &b| (high[a] - low[a]).total_cmp(&(high[b] - low[b])))
        .unwrap();
    let cut = (indices.len().div_ceil(TILE_POINTS) / 2) * TILE_POINTS;
    indices.select_nth_unstable_by(cut, |&a, &b| {
        points[a as u32 as usize][axis]
            .total_cmp(&points[b as u32 as usize][axis])
            .then(a.cmp(&b))
    });
    let (left, right) = indices.split_at_mut(cut);
    partition_grid_points(points, left);
    partition_grid_points(points, right);
}

#[inline]
const fn spread10(mut x: u32) -> u32 {
    x &= 0x3ff;
    x = (x | (x << 16)) & 0x0300_00ff;
    x = (x | (x << 8)) & 0x0300_f00f;
    x = (x | (x << 4)) & 0x030c_30c3;
    (x | (x << 2)) & 0x0924_9249
}

#[inline]
const fn hermite_count(order: usize) -> usize {
    (order + 1) * (order + 2) * (order + 3) / 6
}

#[inline]
const fn hermite_idx(t: usize, u: usize, v: usize) -> usize {
    let d = t + u + v;
    let rest = u + v;
    d * (d + 1) * (d + 2) / 6 + rest * (rest + 1) / 2 + v
}

#[inline]
const fn tri_count(order: usize) -> usize {
    (order + 1) * (order + 2) / 2
}

#[inline]
const fn tri_idx(t: usize, u: usize) -> usize {
    let d = t + u;
    d * (d + 1) / 2 + u
}

#[inline]
const fn t_asymptotic(order: usize) -> f64 {
    if order <= 4 {
        48.0
    } else if order <= 8 {
        64.0
    } else {
        84.0
    }
}

#[inline]
fn exponent_bucket(p: f64) -> u8 {
    if p >= 16.0 {
        0
    } else if p >= 4.0 {
        1
    } else if p >= 1.0 {
        2
    } else {
        3
    }
}

fn rt_steps() -> &'static [u32; MAX_HERMITE] {
    static STEPS: OnceLock<[u32; MAX_HERMITE]> = OnceLock::new();
    STEPS.get_or_init(|| {
        let mut steps = [0u32; MAX_HERMITE];
        for d in 1..=MAX_PAIR_ORDER {
            for rest in 0..=d {
                let t = d - rest;
                for v in 0..=rest {
                    let u = rest - v;
                    let idx = hermite_idx(t, u, v);
                    let mut h = [t, u, v];
                    let mut axis = if h[0] == 0 || (h[1] > 0 && h[1] < h[0]) {
                        1
                    } else {
                        0
                    };
                    if h[axis] == 0 || (h[2] > 0 && h[2] < h[axis]) {
                        axis = 2;
                    }
                    h[axis] -= 1;
                    let p1 = hermite_idx(h[0], h[1], h[2]) as u32;
                    let fac = h[axis] as u32;
                    let p2 = if fac > 0 {
                        h[axis] -= 1;
                        hermite_idx(h[0], h[1], h[2]) as u32
                    } else {
                        0
                    };
                    steps[idx] = p1 | (p2 << 10) | (fac << 20) | ((axis as u32) << 24);
                }
            }
        }
        steps
    })
}

fn rt2d_steps() -> &'static [u32; MAX_TRI] {
    static STEPS: OnceLock<[u32; MAX_TRI]> = OnceLock::new();
    STEPS.get_or_init(|| {
        let mut steps = [0u32; MAX_TRI];
        for d in 1..=MAX_PAIR_ORDER {
            for u in 0..=d {
                let t = d - u;
                let idx = tri_idx(t, u);
                let mut h = [t, u];
                let axis = if h[0] == 0 || (h[1] > 0 && h[1] < h[0]) {
                    1
                } else {
                    0
                };
                h[axis] -= 1;
                let p1 = tri_idx(h[0], h[1]) as u32;
                let fac = h[axis] as u32;
                let p2 = if fac > 0 {
                    h[axis] -= 1;
                    tri_idx(h[0], h[1]) as u32
                } else {
                    0
                };
                steps[idx] = p1 | (p2 << 8) | (fac << 16) | ((axis as u32) << 24);
            }
        }
        steps
    })
}

const ET_BUF_LEN: usize = (MAX_L + 1) * (MAX_L + 1) * (MAX_PAIR_ORDER + 1);

#[inline]
fn fill_et_axis(
    li: usize,
    lj: usize,
    p: f64,
    pa: f64,
    pb: f64,
    values: &mut [f64; ET_BUF_LEN],
) -> usize {
    let lij = li + lj;
    let stride_j = lij + 1;
    let stride_i = (lj + 1) * stride_j;
    let total_len = (li + 1) * stride_i;
    values[..total_len].fill(0.0);
    values[0] = 1.0;
    let inv_2p = 0.5 / p;
    for j in 1..=lj {
        let prev = (j - 1) * stride_j;
        let cur = j * stride_j;
        values[cur] = pb * values[prev] + values[prev + 1];
        for t in 1..=lij {
            values[cur + t] = (j as f64) * values[prev + t - 1] * inv_2p / (t as f64);
        }
    }
    for i in 1..=li {
        let prev = (i - 1) * stride_i;
        let cur = i * stride_i;
        values[cur] = pa * values[prev] + values[prev + 1];
        for t in 1..=lij {
            values[cur + t] = (i as f64) * values[prev + t - 1] * inv_2p / (t as f64);
        }
    }
    for i in 1..=li {
        for j in 1..=lj {
            let cur = i * stride_i + j * stride_j;
            let prev_i = (i - 1) * stride_i + j * stride_j;
            let prev_j = i * stride_i + (j - 1) * stride_j;
            values[cur] = pb * values[prev_j] + values[prev_j + 1];
            for t in 1..=lij {
                values[cur + t] = ((i as f64) * values[prev_i + t - 1]
                    + (j as f64) * values[prev_j + t - 1])
                    * inv_2p
                    / (t as f64);
            }
        }
    }
    total_len
}

fn effective_order(weights: &[f64], max_order: usize) -> Option<usize> {
    for d in (0..=max_order).rev() {
        let start = if d == 0 { 0 } else { hermite_count(d - 1) };
        let end = hermite_count(d);
        if weights[start..end]
            .iter()
            .any(|v| v.abs() > WEIGHT_TRIM_TOL)
        {
            return Some(d);
        }
    }
    None
}

/// Modulo-Laplacian (`d^2/dz^2 = -d^2/dx^2 - d^2/dy^2`) reduced far-field moments.
/// Every surviving derivative has `v in {0, 1}`, yielding `(L + 1)^2` components
/// (`h0` of length `(L+1)(L+2)/2` for `v = 0` and `h1` of length `L(L+1)/2` for `v = 1`).
#[derive(Debug)]
struct HarmonicMoments {
    order: usize,
    norms: [f64; 5],
    h0: Box<[f64]>,
    h1: Box<[f64]>,
}

fn build_harmonic_moments(m: &mut [f64], raw_order: usize, trim: f64) -> Option<HarmonicMoments> {
    if raw_order >= 2 {
        for v in (2..=raw_order).rev() {
            for t in 0..=(raw_order - v) {
                for u in 0..=(raw_order - v - t) {
                    let c = m[hermite_idx(t, u, v)];
                    if c != 0.0 {
                        m[hermite_idx(t + 2, u, v - 2)] -= c;
                        m[hermite_idx(t, u + 2, v - 2)] -= c;
                        m[hermite_idx(t, u, v)] = 0.0;
                    }
                }
            }
        }
    }
    let mut far_order = None;
    for d in (0..=raw_order).rev() {
        let even_nonzero = (0..=d).any(|u| m[hermite_idx(d - u, u, 0)].abs() > trim);
        let odd_nonzero =
            d >= 1 && (0..=(d - 1)).any(|u| m[hermite_idx(d - 1 - u, u, 1)].abs() > trim);
        if even_nonzero || odd_nonzero {
            far_order = Some(d);
            break;
        }
    }
    let order = far_order?;
    let mut h0 = vec![0.0; tri_count(order)];
    for d in 0..=order {
        for u in 0..=d {
            let t = d - u;
            h0[tri_idx(t, u)] = m[hermite_idx(t, u, 0)];
        }
    }
    let mut h1 = if order == 0 {
        Vec::new()
    } else {
        let mut odd = vec![0.0; tri_count(order - 1)];
        for d in 0..=(order - 1) {
            for u in 0..=d {
                let t = d - u;
                odd[tri_idx(t, u)] = m[hermite_idx(t, u, 1)];
            }
        }
        odd
    };
    h0.shrink_to_fit();
    h1.shrink_to_fit();
    let mut norms = [0.0; 5];
    for l in 0..=order.min(4) {
        for u in 0..=l {
            norms[l] += h0[tri_idx(l - u, u)].abs();
        }
        for u in 0..l {
            norms[l] += h1[tri_idx(l - u - 1, u)].abs();
        }
    }
    Some(HarmonicMoments {
        order,
        norms,
        h0: h0.into_boxed_slice(),
        h1: h1.into_boxed_slice(),
    })
}

#[derive(Debug)]
struct HermitePrimitive {
    p: f64,
    order: usize,
    t_cut: f64,
    d: Box<[f64]>,
    far: Option<Arc<HarmonicMoments>>,
}

#[derive(Debug)]
struct ExponentBucket {
    p_min: f64,
    t_cut: f64,
    far: Option<Arc<HarmonicMoments>>,
    prims: Box<[HermitePrimitive]>,
}

#[derive(Debug)]
struct CenterGroup {
    center: [f64; 3],
    anchor: usize,
    p_min: f64,
    t_cut: f64,
    far: Option<Arc<HarmonicMoments>>,
    buckets: Box<[ExponentBucket]>,
}

/// Exact Coulomb potential of a retained real AO density. Shell transforms,
/// density contraction, overlap screening, coincident-center merging, and
/// harmonic far-field multipole centers are prepared once. Storage does not
/// depend on the number of requested points.
#[derive(Clone, Debug)]
pub struct GridCoulombPotential {
    data: Arc<ContractedDensity>,
}

#[derive(Debug)]
struct ContractedDensity {
    density: Box<[f64]>,
    centers: Vec<CenterGroup>,
    shell_centers: Vec<[f64; 3]>,
    grid_expansions: OnceLock<GridExpansion>,
    expansion_lock: Mutex<()>,
}

impl GridCoulombPotential {
    pub(super) fn new(basis: &Basis, density: &[f64]) -> Self {
        let nao = basis.nao();
        assert_eq!(density.len(), nao * nao, "Coulomb potential density shape");
        assert!(
            density.iter().all(|value| value.is_finite()),
            "Coulomb potential density must be finite"
        );
        let mut cache = basis.coulomb_cache.lock().unwrap();
        if let Some(plan) = cache.as_ref() {
            if plan.data.density.as_ref() == density {
                return plan.clone();
            }
        }
        let plan = Self::contract(basis, density);
        *cache = Some(plan.clone());
        plan
    }

    fn contract(basis: &Basis, density: &[f64]) -> Self {
        let nao = basis.nao();
        let offsets = basis.offsets();
        let shell_atoms = basis.shell_atom();
        let shells = basis.shells();
        let effective: Vec<Vec<f64>> = shells.iter().map(effective_coeffs).collect();

        // Key: (center_bits, bucket, p_bits) -> (max_order, hermite_d)
        let mut merged: BTreeMap<([u64; 3], u8, u64), (usize, Vec<f64>, usize)> = BTreeMap::new();
        let mut ex = [0.0f64; ET_BUF_LEN];
        let mut ey = [0.0f64; ET_BUF_LEN];
        let mut ez = [0.0f64; ET_BUF_LEN];

        for (si, sa) in shells.iter().enumerate() {
            for (sj, sb) in shells.iter().enumerate().take(si + 1) {
                let (na, nb) = (sa.n_cart(), sb.n_cart());
                let (naf, nbf) = (sa.n_func(), sb.n_func());
                let mut block = vec![0.0; naf * nbf];
                for a in 0..naf {
                    for b in 0..nbf {
                        block[a * nbf + b] = density[(offsets[si] + a) * nao + offsets[sj] + b];
                        if si != sj {
                            block[a * nbf + b] +=
                                density[(offsets[sj] + b) * nao + offsets[si] + a];
                        }
                    }
                }
                if block.iter().all(|&value| value == 0.0) {
                    continue;
                }
                let ta = crate::spherical::shell_transform_ref(sa);
                let tb = crate::spherical::shell_transform_ref(sb);
                let mut cartesian = vec![0.0; na * nb];
                for a in 0..naf {
                    for ca in 0..na {
                        let left = ta.map_or(if a == ca { 1.0 } else { 0.0 }, |t| t[a * na + ca]);
                        if left == 0.0 {
                            continue;
                        }
                        for b in 0..nbf {
                            let weight = left * block[a * nbf + b];
                            if weight == 0.0 {
                                continue;
                            }
                            for cb in 0..nb {
                                let right =
                                    tb.map_or(if b == cb { 1.0 } else { 0.0 }, |t| t[b * nb + cb]);
                                cartesian[ca * nb + cb] += weight * right;
                            }
                        }
                    }
                }
                let cart_max = cartesian.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                if cart_max == 0.0 {
                    continue;
                }

                let (la, lb) = (sa.l(), sb.l());
                let lij = la + lb;
                let comps_a = cart_components_ref(la);
                let comps_b = cart_components_ref(lb);
                let mut active_cart = Vec::with_capacity(na * nb);
                for (ca_idx, &ca) in comps_a.iter().enumerate() {
                    for (cb_idx, &cb) in comps_b.iter().enumerate() {
                        let w = cartesian[ca_idx * nb + cb_idx];
                        if w != 0.0 {
                            active_cart.push((ca, cb, w));
                        }
                    }
                }

                let a_center = sa.center();
                let b_center = sb.center();
                let ab = [
                    a_center[0] - b_center[0],
                    a_center[1] - b_center[1],
                    a_center[2] - b_center[2],
                ];
                let ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                let stride_j = lij + 1;
                let stride_i = (lb + 1) * stride_j;
                let h_len = hermite_count(lij);

                for (pi, &a_eff) in effective[si].iter().enumerate() {
                    let alpha = sa.exponents()[pi];
                    for (pj, &b_eff) in effective[sj].iter().enumerate() {
                        let beta = sb.exponents()[pj];
                        let p = alpha + beta;
                        let mu = alpha * beta / p;
                        let k_pref = (2.0 * PI / p) * (-mu * ab2).exp() * a_eff * b_eff;
                        if k_pref.abs() * cart_max < PRIM_SCREEN_TOL {
                            continue;
                        }
                        let p_center: [f64; 3] = std::array::from_fn(|axis| {
                            (alpha * a_center[axis] + beta * b_center[axis]) / p
                        });
                        let pa: [f64; 3] =
                            std::array::from_fn(|axis| p_center[axis] - a_center[axis]);
                        let pb: [f64; 3] =
                            std::array::from_fn(|axis| p_center[axis] - b_center[axis]);

                        fill_et_axis(la, lb, p, pa[0], pb[0], &mut ex);
                        fill_et_axis(la, lb, p, pa[1], pb[1], &mut ey);
                        fill_et_axis(la, lb, p, pa[2], pb[2], &mut ez);

                        let key = (p_center.map(f64::to_bits), exponent_bucket(p), p.to_bits());
                        let entry = merged.entry(key).or_insert_with(|| {
                            // The larger exponent places the product nearer its shell center.
                            let anchor = if alpha >= beta {
                                shell_atoms[si]
                            } else {
                                shell_atoms[sj]
                            };
                            (lij, vec![0.0; h_len], anchor)
                        });
                        if lij > entry.0 {
                            entry.0 = lij;
                            entry.1.resize(hermite_count(lij), 0.0);
                        }
                        let d_out = &mut entry.1;

                        for &(ca, cb, cart_w) in &active_cart {
                            let w = k_pref * cart_w;
                            let ox = ca[0] * stride_i + cb[0] * stride_j;
                            let oy = ca[1] * stride_i + cb[1] * stride_j;
                            let oz = ca[2] * stride_i + cb[2] * stride_j;
                            let tx_max = ca[0] + cb[0];
                            let ty_max = ca[1] + cb[1];
                            let tz_max = ca[2] + cb[2];
                            for t in 0..=tx_max {
                                let wx = w * ex[ox + t];
                                if wx == 0.0 {
                                    continue;
                                }
                                for u in 0..=ty_max {
                                    let wxy = wx * ey[oy + u];
                                    if wxy == 0.0 {
                                        continue;
                                    }
                                    for v in 0..=tz_max {
                                        d_out[hermite_idx(t, u, v)] += wxy * ez[oz + v];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Group merged primitives by unique center P and exponent bucket.
        let half_sqrt_pi = 0.5 * PI.sqrt();
        let mut center_map: BTreeMap<[u64; 3], (usize, [Vec<(HermitePrimitive, Vec<f64>)>; 4])> =
            BTreeMap::new();
        let mut max_finite_order = 0usize;
        let mut max_far_order = 0usize;
        let tail_budget = expansion::GAUSSIAN_ERROR / merged.len().max(1) as f64;

        for ((center_bits, bucket, p_bits), (max_ord, mut d, anchor)) in merged {
            let Some(order) = effective_order(&d, max_ord) else {
                continue;
            };
            max_finite_order = max_finite_order.max(order);
            let len = hermite_count(order);
            d.truncate(len);
            let p = f64::from_bits(p_bits);
            let asymp_scale = half_sqrt_pi / p.sqrt();
            let raw_m: Vec<f64> = d.iter().map(|&v| v * asymp_scale).collect();
            let mut prim_m = raw_m.clone();
            let far = build_harmonic_moments(&mut prim_m, order, WEIGHT_TRIM_TOL);
            let retained = far.as_ref().map_or(0, |h| hermite_count(h.order));
            let full_projection = prim_m[retained..].iter().all(|&weight| weight == 0.0);
            let mut cutoff = if full_projection {
                expansion::gaussian_cutoff(p, &d, order, tail_budget)
            } else {
                t_asymptotic(order)
            };
            if cutoff < p * expansion::seed_radius(order).powi(2) {
                cutoff = t_asymptotic(order);
            }
            if let Some(hm) = &far {
                max_far_order = max_far_order.max(hm.order);
            }
            let (_, lists) = center_map
                .entry(center_bits)
                .or_insert_with(|| (anchor, Default::default()));
            lists[bucket as usize].push((
                HermitePrimitive {
                    p,
                    order,
                    // Retain unprojected order cutoff: Laplacian traces only vanish once exp(-p*r^2) does.
                    t_cut: cutoff,
                    d: d.into_boxed_slice(),
                    far: far.map(Arc::new),
                },
                raw_m,
            ));
        }

        let mut centers = Vec::with_capacity(center_map.len());
        for (center_bits, (anchor, bucket_lists)) in center_map {
            let center = center_bits.map(f64::from_bits);
            let mut center_p_min = f64::INFINITY;
            let mut center_finite_order = 0usize;
            let mut buckets = Vec::with_capacity(4);
            let mut raw_center_m: Vec<f64> = Vec::new();

            for mut list in bucket_lists {
                if list.is_empty() {
                    continue;
                }
                list.sort_by(|a, b| b.0.p.total_cmp(&a.0.p));
                let bucket_p_min = list
                    .iter()
                    .fold(f64::INFINITY, |acc, (pr, _)| acc.min(pr.p));
                let bucket_order = list.iter().fold(0usize, |acc, (pr, _)| acc.max(pr.order));
                center_p_min = center_p_min.min(bucket_p_min);
                center_finite_order = center_finite_order.max(bucket_order);

                let mut raw_bucket_m = vec![0.0; hermite_count(bucket_order)];
                let mut prims = Vec::with_capacity(list.len());
                for (pr, raw_m) in list {
                    for (dst, &src) in raw_bucket_m.iter_mut().zip(raw_m.iter()) {
                        *dst += src;
                    }
                    prims.push(pr);
                }
                if raw_center_m.len() < raw_bucket_m.len() {
                    raw_center_m.resize(raw_bucket_m.len(), 0.0);
                }
                for (dst, &src) in raw_center_m.iter_mut().zip(raw_bucket_m.iter()) {
                    *dst += src;
                }

                let bucket_far = match prims.as_slice() {
                    [single] => single.far.clone(),
                    _ => build_harmonic_moments(&mut raw_bucket_m, bucket_order, WEIGHT_TRIM_TOL)
                        .map(Arc::new),
                };
                if let Some(hm) = &bucket_far {
                    max_far_order = max_far_order.max(hm.order);
                }
                buckets.push(ExponentBucket {
                    p_min: bucket_p_min,
                    t_cut: if prims.len() == 1 {
                        prims[0].t_cut
                    } else {
                        t_asymptotic(bucket_order)
                    },
                    far: bucket_far,
                    prims: prims.into_boxed_slice(),
                });
            }

            let center_far = match buckets.as_slice() {
                [single] => single.far.clone(),
                _ => {
                    build_harmonic_moments(&mut raw_center_m, center_finite_order, WEIGHT_TRIM_TOL)
                        .map(Arc::new)
                }
            };
            if let Some(hm) = &center_far {
                max_far_order = max_far_order.max(hm.order);
            }
            let t_cut = if buckets.len() == 1 {
                buckets[0].t_cut
            } else {
                t_asymptotic(center_finite_order)
            };
            centers.push(CenterGroup {
                center,
                anchor,
                p_min: center_p_min,
                t_cut,
                far: center_far,
                buckets: buckets.into_boxed_slice(),
            });
        }

        centers.sort_by(|a, b| {
            a.center[0]
                .total_cmp(&b.center[0])
                .then_with(|| a.center[1].total_cmp(&b.center[1]))
                .then_with(|| a.center[2].total_cmp(&b.center[2]))
        });

        // Initialize high-order recurrence schedules eagerly when present.
        if max_finite_order >= 5 {
            let _ = rt_steps();
        }
        if max_far_order >= 5 {
            let _ = rt2d_steps();
        }

        Self {
            data: Arc::new(ContractedDensity {
                density: density.into(),
                centers,
                shell_centers: basis.atoms(),
                grid_expansions: OnceLock::new(),
                expansion_lock: Mutex::new(()),
            }),
        }
    }

    pub fn evaluate(&self, points: &[[f64; 3]]) -> Vec<f64> {
        let mut values = vec![0.0; points.len()];
        self.evaluate_into(points, &mut values);
        values
    }

    pub fn evaluate_into(&self, points: &[[f64; 3]], values: &mut [f64]) {
        self.evaluate_blocks(points, values, None);
    }

    /// Prepare source cells within the caller's remaining workspace.
    /// Relative to the existing Gaussian far-field convention, the source
    /// translations, target translations, and earlier tail cutoffs allocate
    /// 2e-13 atomic units of additional absolute truncation error.
    pub fn prepare_grid_expansions(&mut self, workspace_bytes: usize) {
        let data = &self.data;
        if data.grid_expansions.get().is_none() {
            let _guard = data.expansion_lock.lock().unwrap();
            if data.grid_expansions.get().is_none() {
                if let Some(expansion) =
                    GridExpansion::prepare(&data.centers, &data.shell_centers, workspace_bytes)
                {
                    let _ = data.grid_expansions.set(expansion);
                }
            }
        }
    }

    /// Evaluate a grid block using the prepared expansions where admissible.
    pub fn evaluate_grid_block_into(&self, points: &[[f64; 3]], values: &mut [f64]) {
        self.evaluate_blocks(points, values, self.data.grid_expansions.get());
    }

    /// Retained heap storage for grid workspace accounting.
    pub fn retained_bytes(&self) -> usize {
        let harmonic = |h: &Option<Arc<HarmonicMoments>>| {
            h.as_ref().map_or(0, |h| {
                size_of::<HarmonicMoments>()
                    + 2 * size_of::<usize>()
                    + (h.h0.len() + h.h1.len()) * size_of::<f64>()
            })
        };
        let data = &self.data;
        let mut bytes = size_of_val(data.density.as_ref())
            + data.shell_centers.capacity() * size_of::<[f64; 3]>()
            + data.centers.capacity() * size_of::<CenterGroup>();
        for g in &data.centers {
            bytes += size_of_val(g.buckets.as_ref());
            if g.buckets.len() > 1 {
                bytes += harmonic(&g.far);
            }
            for b in &g.buckets {
                bytes += size_of_val(b.prims.as_ref());
                if b.prims.len() > 1 {
                    bytes += harmonic(&b.far);
                }
                for p in &b.prims {
                    bytes += harmonic(&p.far) + size_of_val(p.d.as_ref());
                }
            }
        }
        bytes
            + data
                .grid_expansions
                .get()
                .map_or(0, GridExpansion::retained_bytes)
    }

    fn evaluate_blocks(
        &self,
        points: &[[f64; 3]],
        values: &mut [f64],
        anchors: Option<&GridExpansion>,
    ) {
        assert_eq!(
            points.len(),
            values.len(),
            "Coulomb potential output length"
        );
        if points.is_empty() {
            return;
        }
        if self.data.centers.is_empty() {
            values.fill(0.0);
            return;
        }
        if (TILE_POINTS..=MAX_MORTON_POINTS).contains(&points.len())
            && self.evaluate_morton(points, values, anchors)
        {
            return;
        }
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= 1024 {
            points
                .par_chunks(TILE_POINTS)
                .zip(values.par_chunks_mut(TILE_POINTS))
                .for_each(|(pts, vals)| self.fill_tile(pts, vals, anchors));
            return;
        }
        for (pts, vals) in points
            .chunks(TILE_POINTS)
            .zip(values.chunks_mut(TILE_POINTS))
        {
            self.fill_tile(pts, vals, anchors);
        }
    }

    fn evaluate_morton(
        &self,
        points: &[[f64; 3]],
        values: &mut [f64],
        anchors: Option<&GridExpansion>,
    ) -> bool {
        let mut pmin = [f64::INFINITY; 3];
        let mut pmax = [f64::NEG_INFINITY; 3];
        for p in points {
            for axis in 0..3 {
                pmin[axis] = pmin[axis].min(p[axis]);
                pmax[axis] = pmax[axis].max(p[axis]);
            }
        }
        let span: [f64; 3] = std::array::from_fn(|axis| pmax[axis] - pmin[axis]);
        if span.iter().any(|s| !s.is_finite()) {
            return false;
        }
        let scale: [f64; 3] = std::array::from_fn(|axis| {
            if span[axis] > 0.0 {
                1023.0 / span[axis]
            } else {
                0.0
            }
        });
        let mut keys: Vec<u64> = points
            .iter()
            .enumerate()
            .map(|(idx, p)| {
                let kx = ((p[0] - pmin[0]) * scale[0]).clamp(0.0, 1023.0) as u32;
                let ky = ((p[1] - pmin[1]) * scale[1]).clamp(0.0, 1023.0) as u32;
                let kz = ((p[2] - pmin[2]) * scale[2]).clamp(0.0, 1023.0) as u32;
                let code = spread10(kx) | (spread10(ky) << 1) | (spread10(kz) << 2);
                (u64::from(code) << 32) | (idx as u64)
            })
            .collect();
        if anchors.is_some() {
            partition_grid_points(points, &mut keys);
        }
        // Morton order keeps the four lanes of each packet close together.
        for tile in keys.chunks_mut(if anchors.is_some() {
            TILE_POINTS
        } else {
            points.len()
        }) {
            tile.sort_unstable();
        }

        let sorted_pts: Vec<[f64; 3]> = keys
            .iter()
            .map(|&key| points[key as u32 as usize])
            .collect();
        let mut sorted_vals = vec![0.0; points.len()];

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        if points.len() >= 1024 {
            sorted_pts
                .par_chunks(TILE_POINTS)
                .zip(sorted_vals.par_chunks_mut(TILE_POINTS))
                .for_each(|(pts, vals)| self.fill_tile(pts, vals, anchors));
        } else {
            for (pts, vals) in sorted_pts
                .chunks(TILE_POINTS)
                .zip(sorted_vals.chunks_mut(TILE_POINTS))
            {
                self.fill_tile(pts, vals, anchors);
            }
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        for (pts, vals) in sorted_pts
            .chunks(TILE_POINTS)
            .zip(sorted_vals.chunks_mut(TILE_POINTS))
        {
            self.fill_tile(pts, vals, anchors);
        }

        for (&key, &val) in keys.iter().zip(&sorted_vals) {
            values[key as u32 as usize] = val;
        }
        true
    }

    fn fill_tile(&self, points: &[[f64; 3]], values: &mut [f64], anchors: Option<&GridExpansion>) {
        debug_assert!(!points.is_empty() && points.len() <= TILE_POINTS);
        let len = points.len();
        let full_packets = len / 4;
        let rem = len % 4;
        let n_packets = full_packets + usize::from(rem > 0);

        let mut pts_soa = [[[0.0f64; 4]; 3]; TILE_PACKETS];
        let mut min_xyz = [f64::INFINITY; 3];
        let mut max_xyz = [f64::NEG_INFINITY; 3];

        for pkt in 0..full_packets {
            let base = 4 * pkt;
            for k in 0..4 {
                let p = points[base + k];
                for axis in 0..3 {
                    pts_soa[pkt][axis][k] = p[axis];
                    min_xyz[axis] = min_xyz[axis].min(p[axis]);
                    max_xyz[axis] = max_xyz[axis].max(p[axis]);
                }
            }
        }
        if rem > 0 {
            let base = 4 * full_packets;
            let last = points[len - 1];
            for k in 0..4 {
                let p = if k < rem { points[base + k] } else { last };
                for axis in 0..3 {
                    pts_soa[full_packets][axis][k] = p[axis];
                    if k < rem {
                        min_xyz[axis] = min_xyz[axis].min(p[axis]);
                        max_xyz[axis] = max_xyz[axis].max(p[axis]);
                    }
                }
            }
        }

        let mut totals = [[0.0f64; 4]; TILE_PACKETS];
        let mut local = local::Local::new(
            min_xyz,
            max_xyz,
            expansion::LOCAL_ERROR / self.data.centers.len() as f64,
        );
        let mut seeds = [[0.0f64; 4]; MAX_PAIR_ORDER + 1];
        let mut r_buf = [[0.0f64; 4]; MAX_HERMITE];
        let mut r2d = [[0.0f64; 4]; MAX_TRI];

        expansion::visit_tile(&self.data.centers, anchors, min_xyz, max_xyz, |source| {
            let group = match source {
                Contribution::Near(group) => group,
                Contribution::Far(c, hm, solid) => {
                    if anchors.is_some() && local.add(c, hm) {
                        return;
                    }
                    for pkt in 0..n_packets {
                        let p = &pts_soa[pkt];
                        let q: [[f64; 4]; 3] = std::array::from_fn(|axis| {
                            std::array::from_fn(|k| c[axis] - p[axis][k])
                        });
                        let r2: [f64; 4] = std::array::from_fn(|k| {
                            q[0][k] * q[0][k] + q[1][k] * q[1][k] + q[2][k] * q[2][k]
                        });
                        let add = if let Some(solid) = solid {
                            solid.packet(&q, r2)
                        } else {
                            laplace_seeds4(hm.order, r2, &mut seeds);
                            contract_harmonic4(hm, &q, &seeds, &mut r2d)
                        };
                        for k in 0..4 {
                            totals[pkt][k] += add[k];
                        }
                    }
                    return;
                }
            };

            // Near or straddling tile: classify each 4-point packet at center P once.
            let c = group.center;
            let single = match group.buckets.as_ref() {
                [bucket] => match bucket.prims.as_ref() {
                    [prim] => Some(prim),
                    _ => None,
                },
                _ => None,
            };
            for pkt in 0..n_packets {
                let p = &pts_soa[pkt];
                let q: [[f64; 4]; 3] =
                    std::array::from_fn(|axis| std::array::from_fn(|k| c[axis] - p[axis][k]));
                let r2: [f64; 4] = std::array::from_fn(|k| {
                    q[0][k] * q[0][k] + q[1][k] * q[1][k] + q[2][k] * q[2][k]
                });
                if let Some(prim) = single {
                    eval_prim4_into(
                        prim,
                        &q,
                        r2,
                        &mut totals[pkt],
                        &mut seeds,
                        &mut r_buf,
                        &mut r2d,
                    );
                    continue;
                }
                let far: [bool; 4] = std::array::from_fn(|k| group.p_min * r2[k] >= group.t_cut);
                if far == [true; 4] {
                    if let Some(hm) = &group.far {
                        laplace_seeds4(hm.order, r2, &mut seeds);
                        let add = contract_harmonic4(hm, &q, &seeds, &mut r2d);
                        for k in 0..4 {
                            totals[pkt][k] += add[k];
                        }
                    }
                } else if far == [false; 4] {
                    eval_buckets4(
                        &group.buckets,
                        &q,
                        r2,
                        &mut totals[pkt],
                        &mut seeds,
                        &mut r_buf,
                        &mut r2d,
                    );
                } else {
                    // Straddling boundary packet: accumulate near lanes directly onto incoming
                    // totals[pkt] so rounding order matches singleton evaluation bit-for-bit.
                    let mut near_total = totals[pkt];
                    eval_buckets4(
                        &group.buckets,
                        &q,
                        r2,
                        &mut near_total,
                        &mut seeds,
                        &mut r_buf,
                        &mut r2d,
                    );
                    let far_add = if let Some(hm) = &group.far {
                        let safe_r2 = std::array::from_fn(|k| if far[k] { r2[k] } else { 1.0 });
                        laplace_seeds4(hm.order, safe_r2, &mut seeds);
                        Some(contract_harmonic4(hm, &q, &seeds, &mut r2d))
                    } else {
                        None
                    };
                    for k in 0..4 {
                        totals[pkt][k] = if far[k] {
                            match far_add {
                                Some(add) => totals[pkt][k] + add[k],
                                None => totals[pkt][k],
                            }
                        } else {
                            near_total[k]
                        };
                    }
                }
            }
        });

        for pkt in 0..full_packets {
            let base = 4 * pkt;
            for k in 0..4 {
                values[base + k] = totals[pkt][k] + local.value(points[base + k]);
            }
        }
        if rem > 0 {
            let base = 4 * full_packets;
            for k in 0..rem {
                values[base + k] = totals[full_packets][k] + local.value(points[base + k]);
            }
        }
    }
}

#[inline]
fn eval_buckets4(
    buckets: &[ExponentBucket],
    q: &[[f64; 4]; 3],
    r2: [f64; 4],
    total: &mut [f64; 4],
    seeds: &mut [[f64; 4]; MAX_PAIR_ORDER + 1],
    r_buf: &mut [[f64; 4]; MAX_HERMITE],
    r2d: &mut [[f64; 4]; MAX_TRI],
) {
    // When a center has only 1 bucket, group_far == [false; 4] already implies bucket_far == [false; 4]
    // when coming from the all-near path, or we check per-bucket on multi-bucket centers.
    for bucket in buckets {
        let far: [bool; 4] = std::array::from_fn(|k| bucket.p_min * r2[k] >= bucket.t_cut);
        if far == [true; 4] {
            if let Some(hm) = &bucket.far {
                laplace_seeds4(hm.order, r2, seeds);
                let add = contract_harmonic4(hm, q, seeds, r2d);
                for k in 0..4 {
                    total[k] += add[k];
                }
            }
        } else if far == [false; 4] {
            for prim in bucket.prims.iter() {
                eval_prim4_into(prim, q, r2, total, seeds, r_buf, r2d);
            }
        } else {
            let mut near_total = *total;
            for prim in bucket.prims.iter() {
                eval_prim4_into(prim, q, r2, &mut near_total, seeds, r_buf, r2d);
            }
            let far_add = if let Some(hm) = &bucket.far {
                let safe_r2 = std::array::from_fn(|k| if far[k] { r2[k] } else { 1.0 });
                laplace_seeds4(hm.order, safe_r2, seeds);
                Some(contract_harmonic4(hm, q, seeds, r2d))
            } else {
                None
            };
            for k in 0..4 {
                total[k] = if far[k] {
                    match far_add {
                        Some(add) => total[k] + add[k],
                        None => total[k],
                    }
                } else {
                    near_total[k]
                };
            }
        }
    }
}

#[inline]
fn eval_prim4_into(
    prim: &HermitePrimitive,
    q: &[[f64; 4]; 3],
    r2: [f64; 4],
    total: &mut [f64; 4],
    seeds: &mut [[f64; 4]; MAX_PAIR_ORDER + 1],
    r_buf: &mut [[f64; 4]; MAX_HERMITE],
    r2d: &mut [[f64; 4]; MAX_TRI],
) {
    let t: [f64; 4] = std::array::from_fn(|k| prim.p * r2[k]);
    let far: [bool; 4] = std::array::from_fn(|k| t[k] >= prim.t_cut);
    if far == [true; 4] {
        if let Some(hm) = &prim.far {
            laplace_seeds4(hm.order, r2, seeds);
            let add = contract_harmonic4(hm, q, seeds, r2d);
            for k in 0..4 {
                total[k] += add[k];
            }
        }
        return;
    }
    boys_array4(prim.order, t, &mut seeds[..=prim.order]);
    let step = -2.0 * prim.p;
    let mut scale = 1.0;
    for slot in &mut seeds[..=prim.order] {
        for v in slot.iter_mut() {
            *v *= scale;
        }
        scale *= step;
    }
    let finite_val = contract4(prim.order, q, seeds, &prim.d, r_buf);
    if far == [false; 4] {
        for k in 0..4 {
            total[k] += finite_val[k];
        }
        return;
    }
    let far_add = if let Some(hm) = &prim.far {
        let safe_r2 = std::array::from_fn(|k| if far[k] { r2[k] } else { 1.0 });
        laplace_seeds4(hm.order, safe_r2, seeds);
        Some(contract_harmonic4(hm, q, seeds, r2d))
    } else {
        None
    };
    for k in 0..4 {
        if far[k] {
            if let Some(add) = far_add {
                total[k] += add[k];
            }
        } else {
            total[k] += finite_val[k];
        }
    }
}

#[inline]
fn laplace_seeds4(order: usize, r2: [f64; 4], seeds: &mut [[f64; 4]; MAX_PAIR_ORDER + 1]) {
    let inv_r: [f64; 4] = std::array::from_fn(|k| 1.0 / r2[k].sqrt());
    seeds[0] = inv_r;
    if order == 0 {
        return;
    }
    let neg_inv_r2: [f64; 4] = std::array::from_fn(|k| -inv_r[k] * inv_r[k]);
    seeds[1] = std::array::from_fn(|k| inv_r[k] * neg_inv_r2[k]);
    for m in 2..=order {
        let odd = (2 * m - 1) as f64;
        let prev = seeds[m - 1];
        seeds[m] = std::array::from_fn(|k| prev[k] * odd * neg_inv_r2[k]);
    }
}

#[inline]
fn contract_harmonic4(
    hm: &HarmonicMoments,
    q: &[[f64; 4]; 3],
    seeds: &[[f64; 4]; MAX_PAIR_ORDER + 1],
    r2d: &mut [[f64; 4]; MAX_TRI],
) -> [f64; 4] {
    let order = hm.order;
    let h0 = &hm.h0;
    let s0 = seeds[0];
    if order == 0 {
        let w0 = h0[0];
        return std::array::from_fn(|k| w0 * s0[k]);
    }
    let h1 = &hm.h1;
    let s1 = seeds[1];
    let (qx, qy, qz) = (q[0], q[1], q[2]);
    if order == 1 {
        return std::array::from_fn(|k| {
            h0[0] * s0[k] + (h0[1] * qx[k] + h0[2] * qy[k] + h1[0] * qz[k]) * s1[k]
        });
    }
    let s2 = seeds[2];
    if order == 2 {
        return std::array::from_fn(|k| {
            let (x, y, z) = (qx[k], qy[k], qz[k]);
            let (p0, p1) = (s0[k], s1[k]);
            let (x2, y2) = (x * s2[k], y * s2[k]);
            let even = h0[0] * p0
                + (h0[1] * x + h0[2] * y) * p1
                + h0[3] * (x * x2 + p1)
                + h0[4] * (x * y2)
                + h0[5] * (y * y2 + p1);
            let odd = h1[0] * p1 + h1[1] * x2 + h1[2] * y2;
            even + z * odd
        });
    }
    let s3 = seeds[3];
    if order == 3 {
        return std::array::from_fn(|k| {
            let (x, y, z) = (qx[k], qy[k], qz[k]);
            let (s0k, p_00, s2k, s3k) = (s0[k], s1[k], s2[k], s3[k]);
            let p_10 = x * s2k;
            let p_01 = y * s2k;
            let (x3, y3) = (x * s3k, y * s3k);
            let p_20 = x * x3 + s2k;
            let p_11 = x * y3;
            let p_02 = y * y3 + s2k;
            let odd = h1[0] * p_00
                + h1[1] * p_10
                + h1[2] * p_01
                + h1[3] * p_20
                + h1[4] * p_11
                + h1[5] * p_02;
            let even = h0[0] * s0k
                + h0[1] * (x * p_00)
                + h0[2] * (y * p_00)
                + h0[3] * (x * p_10 + p_00)
                + h0[4] * (x * p_01)
                + h0[5] * (y * p_01 + p_00)
                + h0[6] * (x * p_20 + 2.0 * p_10)
                + h0[7] * (y * p_20)
                + h0[8] * (x * p_02)
                + h0[9] * (y * p_02 + 2.0 * p_01);
            even + z * odd
        });
    }
    if order == 4 {
        let s4 = seeds[4];
        return std::array::from_fn(|k| {
            let (x, y, z) = (qx[k], qy[k], qz[k]);
            let (s0k, p_00, s2k, s3k, s4k) = (s0[k], s1[k], s2[k], s3[k], s4[k]);
            let p_10 = x * s2k;
            let p_01 = y * s2k;
            let (px2, py2) = (x * s3k, y * s3k);
            let p_20 = x * px2 + s2k;
            let p_11 = x * py2;
            let p_02 = y * py2 + s2k;
            let (x4, y4) = (x * s4k, y * s4k);
            let qxx = x * x4 + s3k;
            let qyy = y * y4 + s3k;
            let p_30 = x * qxx + 2.0 * px2;
            let p_21 = y * qxx;
            let p_12 = x * qyy;
            let p_03 = y * qyy + 2.0 * py2;
            let odd = h1[0] * p_00
                + h1[1] * p_10
                + h1[2] * p_01
                + h1[3] * p_20
                + h1[4] * p_11
                + h1[5] * p_02
                + h1[6] * p_30
                + h1[7] * p_21
                + h1[8] * p_12
                + h1[9] * p_03;
            let even = h0[0] * s0k
                + h0[1] * (x * p_00)
                + h0[2] * (y * p_00)
                + h0[3] * (x * p_10 + p_00)
                + h0[4] * (x * p_01)
                + h0[5] * (y * p_01 + p_00)
                + h0[6] * (x * p_20 + 2.0 * p_10)
                + h0[7] * (y * p_20)
                + h0[8] * (x * p_02)
                + h0[9] * (y * p_02 + 2.0 * p_01)
                + h0[10] * (x * p_30 + 3.0 * p_20)
                + h0[11] * (y * p_30)
                + h0[12] * (x * p_12 + p_02)
                + h0[13] * (x * p_03)
                + h0[14] * (y * p_03 + 3.0 * p_02);
            even + z * odd
        });
    }

    let steps = rt2d_steps();
    r2d[0] = seeds[order];
    for m_rem in (2..=order).rev() {
        let m = m_rem - 1;
        let end_idx = tri_count(order - m);
        for idx in (1..end_idx).rev() {
            let st = steps[idx];
            let p1 = (st & 0xff) as usize;
            let fac = ((st >> 16) & 0xff) as f64;
            let axis = (st >> 24) as usize;
            let r_p1 = r2d[p1];
            let qa = q[axis];
            if fac != 0.0 {
                let r_p2 = r2d[((st >> 8) & 0xff) as usize];
                r2d[idx] = std::array::from_fn(|k| qa[k] * r_p1[k] + fac * r_p2[k]);
            } else {
                r2d[idx] = std::array::from_fn(|k| qa[k] * r_p1[k]);
            }
        }
        r2d[0] = seeds[m];
    }
    let mut odd = [0.0f64; 4];
    for (&weight, r_val) in h1.iter().zip(&r2d[..h1.len()]) {
        for k in 0..4 {
            odd[k] += weight * r_val[k];
        }
    }
    let end_idx = tri_count(order);
    for idx in (1..end_idx).rev() {
        let st = steps[idx];
        let p1 = (st & 0xff) as usize;
        let fac = ((st >> 16) & 0xff) as f64;
        let axis = (st >> 24) as usize;
        let r_p1 = r2d[p1];
        let qa = q[axis];
        if fac != 0.0 {
            let r_p2 = r2d[((st >> 8) & 0xff) as usize];
            r2d[idx] = std::array::from_fn(|k| qa[k] * r_p1[k] + fac * r_p2[k]);
        } else {
            r2d[idx] = std::array::from_fn(|k| qa[k] * r_p1[k]);
        }
    }
    r2d[0] = seeds[0];
    let mut even = [0.0f64; 4];
    for (&weight, r_val) in h0.iter().zip(&r2d[..h0.len()]) {
        for k in 0..4 {
            even[k] += weight * r_val[k];
        }
    }
    std::array::from_fn(|k| even[k] + qz[k] * odd[k])
}

#[inline]
fn contract4(
    order: usize,
    q: &[[f64; 4]; 3],
    seeds: &[[f64; 4]; MAX_PAIR_ORDER + 1],
    w: &[f64],
    r_buf: &mut [[f64; 4]; MAX_HERMITE],
) -> [f64; 4] {
    let s0 = seeds[0];
    if order == 0 {
        let w0 = w[0];
        return std::array::from_fn(|k| w0 * s0[k]);
    }
    let s1 = seeds[1];
    let (qx, qy, qz) = (q[0], q[1], q[2]);
    if order == 1 {
        return std::array::from_fn(|k| {
            w[0] * s0[k] + (w[1] * qx[k] + w[2] * qy[k] + w[3] * qz[k]) * s1[k]
        });
    }
    let s2 = seeds[2];
    if order == 2 {
        return std::array::from_fn(|k| {
            let (x, y, z) = (qx[k], qy[k], qz[k]);
            let (x2, y2, z2) = (x * s2[k], y * s2[k], z * s2[k]);
            w[0] * s0[k]
                + (w[1] * x + w[2] * y + w[3] * z) * s1[k]
                + w[4] * (x * x2 + s1[k])
                + w[5] * (x * y2)
                + w[6] * (x * z2)
                + w[7] * (y * y2 + s1[k])
                + w[8] * (y * z2)
                + w[9] * (z * z2 + s1[k])
        });
    }
    let s3 = seeds[3];
    if order == 3 {
        return std::array::from_fn(|k| {
            let (x, y, z) = (qx[k], qy[k], qz[k]);
            let (x2, y2, z2) = (x * s2[k], y * s2[k], z * s2[k]);
            let (x3, y3, z3) = (x * s3[k], y * s3[k], z * s3[k]);
            let xx = x * x3 + s2[k];
            let xy = x * y3;
            let xz = x * z3;
            let yy = y * y3 + s2[k];
            let yz = y * z3;
            let zz = z * z3 + s2[k];
            w[0] * s0[k]
                + (w[1] * x + w[2] * y + w[3] * z) * s1[k]
                + w[4] * (x * x2 + s1[k])
                + w[5] * (x * y2)
                + w[6] * (x * z2)
                + w[7] * (y * y2 + s1[k])
                + w[8] * (y * z2)
                + w[9] * (z * z2 + s1[k])
                + w[10] * (x * xx + 2.0 * x2)
                + w[11] * (x * xy + y2)
                + w[12] * (x * xz + z2)
                + w[13] * (x * yy)
                + w[14] * (x * yz)
                + w[15] * (x * zz)
                + w[16] * (y * yy + 2.0 * y2)
                + w[17] * (y * yz + z2)
                + w[18] * (y * zz)
                + w[19] * (z * zz + 2.0 * z2)
        });
    }
    if order == 4 {
        let s4 = seeds[4];
        return std::array::from_fn(|k| {
            let (x, y, z) = (qx[k], qy[k], qz[k]);
            let (p1, p2, p3) = (s1[k], s2[k], s3[k]);
            let px2 = x * p3;
            let py2 = y * p3;
            let pz2 = z * p3;
            let p_100 = x * p2;
            let p_010 = y * p2;
            let p_001 = z * p2;
            let p_200 = x * px2 + p2;
            let p_110 = x * py2;
            let p_101 = x * pz2;
            let p_020 = y * py2 + p2;
            let p_011 = y * pz2;
            let p_002 = z * pz2 + p2;
            let (x4, y4, z4) = (x * s4[k], y * s4[k], z * s4[k]);
            let qxx = x * x4 + p3;
            let qxy = x * y4;
            let qxz = x * z4;
            let qyy = y * y4 + p3;
            let qyz = y * z4;
            let qzz = z * z4 + p3;
            let p_300 = x * qxx + 2.0 * px2;
            let p_210 = x * qxy + py2;
            let p_201 = x * qxz + pz2;
            let p_120 = x * qyy;
            let p_111 = x * qyz;
            let p_102 = x * qzz;
            let p_030 = y * qyy + 2.0 * py2;
            let p_021 = y * qyz + pz2;
            let p_012 = y * qzz;
            let p_003 = z * qzz + 2.0 * pz2;

            w[0] * s0[k]
                + w[1] * (x * p1)
                + w[2] * (y * p1)
                + w[3] * (z * p1)
                + w[4] * (x * p_100 + p1)
                + w[5] * (x * p_010)
                + w[6] * (x * p_001)
                + w[7] * (y * p_010 + p1)
                + w[8] * (y * p_001)
                + w[9] * (z * p_001 + p1)
                + w[10] * (x * p_200 + 2.0 * p_100)
                + w[11] * (x * p_110 + p_010)
                + w[12] * (x * p_101 + p_001)
                + w[13] * (x * p_020)
                + w[14] * (x * p_011)
                + w[15] * (x * p_002)
                + w[16] * (y * p_020 + 2.0 * p_010)
                + w[17] * (y * p_011 + p_001)
                + w[18] * (y * p_002)
                + w[19] * (z * p_002 + 2.0 * p_001)
                + w[20] * (x * p_300 + 3.0 * p_200)
                + w[21] * (x * p_210 + 2.0 * p_110)
                + w[22] * (x * p_201 + 2.0 * p_101)
                + w[23] * (x * p_120 + p_020)
                + w[24] * (x * p_111 + p_011)
                + w[25] * (x * p_102 + p_002)
                + w[26] * (x * p_030)
                + w[27] * (x * p_021)
                + w[28] * (x * p_012)
                + w[29] * (x * p_003)
                + w[30] * (y * p_030 + 3.0 * p_020)
                + w[31] * (y * p_021 + 2.0 * p_011)
                + w[32] * (y * p_012 + p_002)
                + w[33] * (y * p_003)
                + w[34] * (z * p_003 + 3.0 * p_002)
        });
    }

    let steps = rt_steps();
    r_buf[0] = seeds[order];
    for m_rem in (1..=order).rev() {
        let m = m_rem - 1;
        let end_idx = hermite_count(order - m);
        for idx in (1..end_idx).rev() {
            let st = steps[idx];
            let p1 = (st & 0x3ff) as usize;
            let fac = ((st >> 20) & 0xf) as f64;
            let axis = (st >> 24) as usize;
            let r_p1 = r_buf[p1];
            let qa = q[axis];
            if fac != 0.0 {
                let r_p2 = r_buf[((st >> 10) & 0x3ff) as usize];
                r_buf[idx] = std::array::from_fn(|k| qa[k] * r_p1[k] + fac * r_p2[k]);
            } else {
                r_buf[idx] = std::array::from_fn(|k| qa[k] * r_p1[k]);
            }
        }
        r_buf[0] = seeds[m];
    }
    let mut sum = [0.0f64; 4];
    for (&weight, r_val) in w.iter().zip(&r_buf[..w.len()]) {
        for k in 0..4 {
            sum[k] += weight * r_val[k];
        }
    }
    sum
}
