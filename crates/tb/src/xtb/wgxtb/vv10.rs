// SPDX-License-Identifier: Apache-2.0
// Formula and derivative conventions follow PySCF dft/numint.py::_vv10nlc
// (Copyright 2022 The PySCF Developers), Vydrov and Van Voorhis,
// J. Chem. Phys. 133, 244103 (2010).
//! Variational spatially-tiled VV10 nonlocal correlation on a molecular quadrature grid.

use crate::error::{Error, Result};
use std::f64::consts::PI;
use std::ops::Range;

const TILE: usize = 32;

#[cfg(feature = "webgpu")]
mod gpu;
#[cfg(test)]
#[path = "vv10/tests.rs"]
mod tests;

/// Standard VV10 parameters for ωB97X-V and ωB97M-V.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vv10Parameters {
    /// Short-range damping parameter `b` (6.0 for ωB97M-V).
    pub b: f64,
    /// Local gap parameter `c` (0.01 for ωB97M-V).
    pub c: f64,
    /// Density screening threshold on both integration arguments (PySCF default `1e-8`).
    pub density_threshold: f64,
}

impl Vv10Parameters {
    /// Canonical ωB97M-V / ωB97X-V nonlocal correlation parameters (`b = 6.0, c = 0.01`).
    pub const WB97M_V: Self = Self {
        b: 6.0,
        c: 0.01,
        density_threshold: 1.0e-8,
    };
}

/// Variational VV10 energy and grid potential derivatives.
#[derive(Debug, Clone)]
pub struct Vv10Output {
    /// Total VV10 nonlocal correlation energy in Hartree.
    pub energy: f64,
    /// Energy per electron (`E = sum_i weight_i * rho_i * exc_i`).
    pub exc: Vec<f64>,
    /// Derivative of `E` with respect to `rho_i` divided by `weight_i`.
    pub vrho: Vec<f64>,
    /// Derivative of `E` with respect to `sigma_i = |grad rho_i|^2` divided by `weight_i`.
    pub vsigma: Vec<f64>,
}

/// Pair-pruning and error-bound diagnostics for spatially tiled VV10.
#[derive(Debug, Clone, Copy, Default)]
pub struct Vv10Diagnostics {
    /// Number of nonzero-weight grid points above `density_threshold`.
    pub active_points: usize,
    /// Number of evaluated ordered point-pair contributions (the CPU shares each off-diagonal kernel).
    pub evaluated_pairs: u64,
    /// Number of omitted point pairs bounded by `tolerance`.
    pub omitted_pairs: u64,
    /// Guaranteed upper bound on omitted VV10 energy in Hartree.
    pub energy_error_bound: f64,
    /// Guaranteed upper bound on omitted `vrho` error.
    pub vrho_error_bound: f64,
    /// Guaranteed upper bound on omitted `vsigma` error.
    pub vsigma_error_bound: f64,
}

#[derive(Clone, Copy)]
struct Point {
    position: [f64; 3],
    rho: f64,
    sigma: f64,
    weighted_rho: f64,
    omega: f64,
    omega_gap_squared: f64,
    kappa: f64,
}

#[derive(Debug, Clone)]
struct GeometryTile {
    range: Range<usize>,
    lo: [f64; 3],
    hi: [f64; 3],
}

/// Geometry-owned KD-tree spatial tiling plan for fast SIMD VV10 evaluation.
#[derive(Debug, Clone)]
pub struct Vv10Plan {
    coords: Vec<[f64; 3]>,
    order: Vec<usize>,
    tiles: Vec<GeometryTile>,
}

fn partition(
    order: &mut [usize],
    coords: &[[f64; 3]],
    start: usize,
    tiles: &mut Vec<GeometryTile>,
) {
    if order.is_empty() {
        return;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &i in order.iter() {
        for a in 0..3 {
            lo[a] = lo[a].min(coords[i][a]);
            hi[a] = hi[a].max(coords[i][a]);
        }
    }
    if order.len() <= TILE {
        tiles.push(GeometryTile {
            range: start..start + order.len(),
            lo,
            hi,
        });
        return;
    }
    let axis = (0..3)
        .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
        .unwrap();
    let middle = order.len() / 2;
    order.select_nth_unstable_by(middle, |&a, &b| {
        coords[a][axis].total_cmp(&coords[b][axis]).then(a.cmp(&b))
    });
    let (left, right) = order.split_at_mut(middle);
    partition(left, coords, start, tiles);
    partition(right, coords, start + middle, tiles);
}

#[derive(Clone)]
struct Lanes4 {
    x: [f64; 4],
    y: [f64; 4],
    z: [f64; 4],
    omega: [f64; 4],
    kappa: [f64; 4],
    weighted_rho: [f64; 4],
}

impl Lanes4 {
    fn new(points: &[Point]) -> Self {
        let p = points[points.len() - 1];
        let mut out = Self {
            x: [p.position[0]; 4],
            y: [p.position[1]; 4],
            z: [p.position[2]; 4],
            omega: [p.omega; 4],
            kappa: [p.kappa; 4],
            weighted_rho: [0.0; 4],
        };
        for (lane, p) in points.iter().enumerate() {
            out.x[lane] = p.position[0];
            out.y[lane] = p.position[1];
            out.z[lane] = p.position[2];
            out.omega[lane] = p.omega;
            out.kappa[lane] = p.kappa;
            out.weighted_rho[lane] = p.weighted_rho;
        }
        out
    }
}

#[derive(Clone, Copy, Default)]
struct Sums4 {
    f: [f64; 4],
    u: [f64; 4],
    w: [f64; 4],
}

struct Pair4 {
    kernel: [f64; 4],
    left: [f64; 4],
    right: [f64; 4],
    r2: [f64; 4],
}

// VV10 Eqs. (2), (18)-(21), JCP 133, 244103 (2010):
// D = 1 / (g g' (g + g')); d_i = D (1/g + 1/(g+g')).
// The right derivative has g' in place of g. Both use the same exact D.
#[inline(always)]
fn pair4(p: &Point, q: &Lanes4) -> Pair4 {
    let mut g = [0.0; 4];
    let mut gp = [0.0; 4];
    let mut gt = [0.0; 4];
    let mut denom = [0.0; 4];
    let mut out = Pair4 {
        kernel: [0.0; 4],
        left: [0.0; 4],
        right: [0.0; 4],
        r2: [0.0; 4],
    };
    for lane in 0..4 {
        let dx = q.x[lane] - p.position[0];
        let dy = q.y[lane] - p.position[1];
        let dz = q.z[lane] - p.position[2];
        let r2 = dx * dx + dy * dy + dz * dz;
        g[lane] = p.omega * r2 + p.kappa;
        gp[lane] = q.omega[lane] * r2 + q.kappa[lane];
        gt[lane] = g[lane] + gp[lane];
        denom[lane] = g[lane] * gp[lane] * gt[lane];
        out.r2[lane] = r2;
    }
    let p01 = denom[0] * denom[1];
    let p23 = denom[2] * denom[3];
    let product = p01 * p23;
    if product.is_finite() && product > 0.0 {
        let inv_all = 1.0 / product;
        let inv01 = inv_all * p23;
        let inv23 = inv_all * p01;
        out.kernel = [
            inv01 * denom[1],
            inv01 * denom[0],
            inv23 * denom[3],
            inv23 * denom[2],
        ];
    } else {
        // The four-way product can overflow while each reciprocal is finite.
        // This path keeps unscreened, widely separated point pairs well-defined.
        for lane in 0..4 {
            out.kernel[lane] = (1.0 / g[lane]) / gp[lane] / gt[lane];
        }
    }
    for lane in 0..4 {
        let d = out.kernel[lane];
        out.left[lane] = d * (d * gp[lane]) * (g[lane] + gt[lane]);
        out.right[lane] = d * (d * g[lane]) * (gp[lane] + gt[lane]);
    }
    out
}

fn accumulate_diagonal(points: &[Point], tile: &Tile, rows: &mut [Sums4]) {
    // Retain ordered pairs inside the small diagonal tile: each self pair occurs once.
    for (local, p) in points.iter().enumerate() {
        let mut f = [0.0; 4];
        let mut u = [0.0; 4];
        let mut w = [0.0; 4];
        for q in &tile.lanes {
            let pair = pair4(p, q);
            for lane in 0..4 {
                let d = q.weighted_rho[lane] * pair.left[lane];
                f[lane] += q.weighted_rho[lane] * pair.kernel[lane];
                u[lane] += d;
                w[lane] += d * pair.r2[lane];
            }
        }
        let row = &mut rows[local / 4];
        let lane = local % 4;
        row.f[lane] += f.into_iter().sum::<f64>();
        row.u[lane] += u.into_iter().sum::<f64>();
        row.w[lane] += w.into_iter().sum::<f64>();
    }
}

fn accumulate_pair(points: &[Point], right: &Tile, rows: &mut [Sums4], back: &mut [Sums4]) {
    for (local, p) in points.iter().enumerate() {
        let mut f = [0.0; 4];
        let mut u = [0.0; 4];
        let mut w = [0.0; 4];
        for (q, qrow) in right.lanes.iter().zip(back.iter_mut()) {
            let pair = pair4(p, q);
            for lane in 0..4 {
                let d = q.weighted_rho[lane] * pair.left[lane];
                f[lane] += q.weighted_rho[lane] * pair.kernel[lane];
                u[lane] += d;
                w[lane] += d * pair.r2[lane];
                let reverse = p.weighted_rho * pair.right[lane];
                qrow.f[lane] += p.weighted_rho * pair.kernel[lane];
                qrow.u[lane] += reverse;
                qrow.w[lane] += reverse * pair.r2[lane];
            }
        }
        let row = &mut rows[local / 4];
        let lane = local % 4;
        row.f[lane] += f.into_iter().sum::<f64>();
        row.u[lane] += u.into_iter().sum::<f64>();
        row.w[lane] += w.into_iter().sum::<f64>();
    }
}

struct Tile {
    geometry: GeometryTile,
    range: Range<usize>,
    lanes: Vec<Lanes4>,
    omega_min: f64,
    kappa_min: f64,
    kappa_max: f64,
    weight_abs_sum: f64,
    rho_derivative_max: f64,
    sigma_derivative_max: f64,
}

#[derive(Clone, Copy, Default)]
struct Bound {
    exc: f64,
    rho: f64,
    sigma: f64,
}

fn minimum_r2(a: &GeometryTile, b: &GeometryTile) -> f64 {
    (0..3)
        .map(|axis| {
            (a.lo[axis] - b.hi[axis])
                .max(b.lo[axis] - a.hi[axis])
                .max(0.0)
                .powi(2)
        })
        .sum()
}

fn omitted_bound(a: &Tile, b: &Tile, r2: f64) -> Bound {
    let g = a.omega_min * r2 + a.kappa_min;
    let gp = b.omega_min * r2 + b.kappa_min;
    let f = b.weight_abs_sum / (g * gp * (g + gp));
    let u = f * (1.0 / g + 1.0 / (g + gp));
    let w = f * (1.0 / a.omega_min + 1.0 / (a.omega_min + b.omega_min));
    let safety = 1.0 + 1.0e-12;
    Bound {
        exc: safety * 0.75 * f,
        rho: safety * 1.5 * (f + u * a.kappa_max / 6.0 + w * a.rho_derivative_max),
        sigma: safety * 1.5 * w * a.sigma_derivative_max,
    }
}

// Keep the bidirectional screening test identical for CPU and GPU schedules.
fn screened_bound(a: &Tile, b: &Tile, tolerance: f64, points: usize) -> Option<Bound> {
    if tolerance == 0.0 { return None; }
    let r2 = minimum_r2(&a.geometry, &b.geometry);
    let ab = omitted_bound(a, b, r2);
    let ba = omitted_bound(b, a, r2);
    let budget_ab = tolerance * b.range.len() as f64 / points.max(1) as f64;
    let budget_ba = tolerance * a.range.len() as f64 / points.max(1) as f64;
    (ab.exc <= budget_ab && ab.rho <= budget_ab && ab.sigma <= budget_ab
        && ba.exc <= budget_ba && ba.rho <= budget_ba && ba.sigma <= budget_ba).then_some(ab)
}

fn potential_row(params: Vv10Parameters, beta: f64, p: &Point, [f, u, w]: [f64; 3]) -> [f64; 3] {
    let dr = ((2.0 * PI / 3.0) * p.rho - 2.0 * p.omega_gap_squared) / p.omega;
    let ds = params.c * p.sigma / (p.rho * p.rho * p.rho * p.omega);
    [beta - 0.75 * f,
     beta - 1.5 * f + 1.5 * (u * p.kappa / 6.0 + w * dr),
     1.5 * w * ds]
}

impl Vv10Plan {
    /// Partition `coords` into KD-tree bounding-box tiles of up to 32 points.
    pub fn new(coords: &[[f64; 3]]) -> Result<Self> {
        if coords.iter().flatten().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput("wgxtb: nonfinite VV10 coordinates".into()));
        }
        let mut order: Vec<_> = (0..coords.len()).collect();
        let mut tiles = Vec::new();
        partition(&mut order, coords, 0, &mut tiles);
        Ok(Self {
            coords: coords.to_vec(),
            order,
            tiles,
        })
    }

    /// Evaluate VV10 energy and potential derivatives (`vrho`, `vsigma`) with tile screening.
    pub fn evaluate(
        &self,
        params: Vv10Parameters,
        tolerance: f64,
        weights: &[f64],
        rho: &[f64],
        sigma: &[f64],
    ) -> Result<(Vv10Output, Vv10Diagnostics)> {
        self.evaluate_impl(params, tolerance, weights, rho, sigma,
            #[cfg(feature = "webgpu")]
            None,
        )
    }

    fn evaluate_impl(
        &self,
        params: Vv10Parameters,
        tolerance: f64,
        weights: &[f64],
        rho: &[f64],
        sigma: &[f64],
        #[cfg(feature = "webgpu")] gpu: Option<&crate::scf::f32_native::WgxtbGpu>,
    ) -> Result<(Vv10Output, Vv10Diagnostics)> {
        let n = self.coords.len();
        if weights.len() != n || rho.len() != n || sigma.len() != n {
            return Err(Error::InvalidInput("wgxtb: mismatched VV10 slice lengths".into()));
        }
        if !params.b.is_finite()
            || params.b <= 0.0
            || !params.c.is_finite()
            || params.c < 0.0
            || !params.density_threshold.is_finite()
            || params.density_threshold < 0.0
            || !tolerance.is_finite()
            || tolerance < 0.0
        {
            return Err(Error::InvalidInput("wgxtb: invalid VV10 settings".into()));
        }
        let kfactor = params.b * 1.5 * PI * (9.0 * PI).powf(-1.0 / 6.0);
        let beta = (3.0 / (params.b * params.b)).powf(0.75) / 32.0;
        let mut points = Vec::with_capacity(n);
        let mut indices = Vec::with_capacity(n);
        let mut tiles = Vec::new();
        for geometry in &self.tiles {
            let mut tile = Tile {
                geometry: geometry.clone(),
                range: points.len()..points.len(),
                lanes: Vec::new(),
                omega_min: f64::INFINITY,
                kappa_min: f64::INFINITY,
                kappa_max: 0.0,
                weight_abs_sum: 0.0,
                rho_derivative_max: 0.0,
                sigma_derivative_max: 0.0,
            };
            for &i in &self.order[geometry.range.clone()] {
                if !rho[i].is_finite()
                    || !sigma[i].is_finite()
                    || sigma[i] < 0.0
                    || !weights[i].is_finite()
                {
                    return Err(Error::InvalidInput(format!("wgxtb: invalid VV10 point {i}")));
                }
                if rho[i] <= 0.0 || rho[i] < params.density_threshold || weights[i] == 0.0 {
                    continue;
                }
                let gap = params.c * (sigma[i] / (rho[i] * rho[i])).powi(2);
                let omega = (gap + (4.0 * PI / 3.0) * rho[i]).sqrt();
                let kappa = kfactor * rho[i].powf(1.0 / 6.0);
                let rw = weights[i] * rho[i];
                let dr = ((2.0 * PI / 3.0) * rho[i] - 2.0 * gap) / omega;
                let ds = params.c * sigma[i] / (rho[i] * rho[i] * rho[i] * omega);
                if [omega, kappa, rw, dr, ds].iter().any(|x| !x.is_finite()) {
                    return Err(Error::Numerical("wgxtb: VV10 preparation overflow".into()));
                }
                tile.omega_min = tile.omega_min.min(omega);
                tile.kappa_min = tile.kappa_min.min(kappa);
                tile.kappa_max = tile.kappa_max.max(kappa);
                tile.weight_abs_sum += rw.abs();
                tile.rho_derivative_max = tile.rho_derivative_max.max(dr.abs());
                tile.sigma_derivative_max = tile.sigma_derivative_max.max(ds.abs());
                points.push(Point {
                    position: self.coords[i],
                    rho: rho[i],
                    sigma: sigma[i],
                    weighted_rho: rw,
                    omega,
                    omega_gap_squared: gap,
                    kappa,
                });
                indices.push(i);
            }
            tile.range.end = points.len();
            if !tile.range.is_empty() {
                tiles.push(tile);
            }
        }
        #[cfg(feature = "webgpu")]
        if let Some(gpu) = gpu {
            return self.finish_webgpu(gpu, params, tolerance, beta, weights, rho, &points, &indices, &tiles);
        }
        let mut lane_offsets = Vec::with_capacity(tiles.len() + 1);
        lane_offsets.push(0);
        for tile in &mut tiles {
            tile.lanes = points[tile.range.clone()].chunks(4).map(Lanes4::new).collect();
            lane_offsets.push(lane_offsets.last().copied().unwrap() + tile.lanes.len());
        }
        let n_tiles = tiles.len();
        let n_threads = if n_tiles >= 16 {
            std::thread::available_parallelism().map(|k| k.get()).unwrap_or(1).min(8)
        } else {
            1
        };
        let work = |worker: usize| {
            let mut rows = vec![Sums4::default(); lane_offsets[n_tiles]];
            let mut errors = vec![Bound::default(); n_tiles];
            let mut omitted = 0_u64;
            // Fixed cyclic ownership balances the triangular work and gives a
            // reproducible reduction without atomics or shared output writes.
            for ia in (worker..n_tiles).step_by(n_threads) {
                let a = &tiles[ia];
                for ib in ia..n_tiles {
                    let b = &tiles[ib];
                    if let Some(ab) = screened_bound(a, b, tolerance, points.len()) {
                        errors[ia].exc += ab.exc;
                        errors[ia].rho += ab.rho;
                        errors[ia].sigma += ab.sigma;
                        omitted += (a.range.len() * b.range.len()) as u64;
                        if ia != ib {
                            let ba = omitted_bound(b, a, minimum_r2(&a.geometry, &b.geometry));
                            errors[ib].exc += ba.exc;
                            errors[ib].rho += ba.rho;
                            errors[ib].sigma += ba.sigma;
                            omitted += (a.range.len() * b.range.len()) as u64;
                        }
                        continue;
                    }
                    if ia == ib {
                        accumulate_diagonal(
                            &points[a.range.clone()], a,
                            &mut rows[lane_offsets[ia]..lane_offsets[ia + 1]],
                        );
                    } else {
                        let (left, right) = rows.split_at_mut(lane_offsets[ib]);
                        accumulate_pair(
                            &points[a.range.clone()], b,
                            &mut left[lane_offsets[ia]..lane_offsets[ia + 1]],
                            &mut right[..b.lanes.len()],
                        );
                    }
                }
            }
            (rows, errors, omitted)
        };
        let results: Vec<_> = if n_threads > 1 {
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..n_threads)
                    .map(|worker| s.spawn(move || work(worker))).collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            })
        } else {
            vec![work(0)]
        };
        let mut results = results.into_iter();
        let (mut rows, mut errors, mut omitted) = results.next().unwrap();
        for (other_rows, other_errors, other_omitted) in results {
            for (row, other) in rows.iter_mut().zip(other_rows) {
                for lane in 0..4 {
                    row.f[lane] += other.f[lane];
                    row.u[lane] += other.u[lane];
                    row.w[lane] += other.w[lane];
                }
            }
            for (error, other) in errors.iter_mut().zip(other_errors) {
                error.exc += other.exc;
                error.rho += other.rho;
                error.sigma += other.sigma;
            }
            omitted += other_omitted;
        }
        let mut out = Vv10Output {
            energy: 0.0,
            exc: vec![0.0; n],
            vrho: vec![0.0; n],
            vsigma: vec![0.0; n],
        };
        let mut stats = Vv10Diagnostics {
            active_points: points.len(),
            ..Default::default()
        };
        stats.omitted_pairs = omitted;
        for (itile, tile) in tiles.iter().enumerate() {
            let error = errors[itile];
            stats.energy_error_bound += tile.weight_abs_sum * error.exc;
            stats.vrho_error_bound = stats.vrho_error_bound.max(error.rho);
            stats.vsigma_error_bound = stats.vsigma_error_bound.max(error.sigma);
            for (local, idx) in tile.range.clone().enumerate() {
                let sums = &rows[lane_offsets[itile] + local / 4];
                let lane = local % 4;
                let row = potential_row(params, beta, &points[idx],
                    [sums.f[lane], sums.u[lane], sums.w[lane]]);
                if row.iter().any(|x| !x.is_finite()) {
                    return Err(Error::Numerical("wgxtb: VV10 accumulation overflow".into()));
                }
                let i = indices[idx];
                out.exc[i] = row[0];
                out.vrho[i] = row[1];
                out.vsigma[i] = row[2];
            }
        }
        out.energy = (0..n).map(|i| weights[i] * rho[i] * out.exc[i]).sum();
        stats.evaluated_pairs = (points.len() as u64) * (points.len() as u64) - stats.omitted_pairs;
        if !out.energy.is_finite() {
            return Err(Error::Numerical("wgxtb: VV10 energy overflow".into()));
        }
        Ok((out, stats))
    }
}
