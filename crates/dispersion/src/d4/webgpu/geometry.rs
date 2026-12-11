//! Geometry-only image plan. Pair/ATM/CN evaluation remains device resident.
use super::{error, GpuResult};
use crate::d4::{PeriodicBoundary, Structure};
use nalgebra::Matrix3;

const PRUNE_MARGIN: f64 = 1.0e-3;
const MAX_CANDIDATE_BOX: u64 = 64_000_000;

pub(super) struct Geometry {
    pub cell: Option<Matrix3<f64>>,
    pub periodic: PeriodicBoundary,
    /// Cartesian translation records followed by bitcast integer lattice indices.
    pub records: Vec<[f32; 4]>,
    pub images: usize,
    pub atm_images: usize,
    pub cn_images: usize,
    pub pair_images: usize,
    pub interaction_images: usize,
}
impl Geometry {
    pub fn new(
        s: &Structure,
        cn_cutoff: f64,
        disp2_cutoff: f64,
        disp3_cutoff: f64,
        byte_limit: u64,
    ) -> GpuResult<Self> {
        if s.periodic == PeriodicBoundary::None {
            return Ok(Self {
                cell: None,
                periodic: s.periodic,
                records: Vec::new(),
                images: 0,
                atm_images: 0,
                cn_images: 0,
                pair_images: 0,
                interaction_images: 0,
            });
        }
        let cell = s
            .lattice
            .as_ref()
            .ok_or_else(|| error("periodic D4 requires lattice vectors"))?
            .vectors;
        if cell.iter().any(|x| !x.is_finite()) {
            return Err(error("nonfinite D4 lattice"));
        }
        let inverse = cell
            .try_inverse()
            .ok_or_else(|| error("singular D4 lattice"))?;
        let flags = mctc::lattice::periodic_flags(s.periodic);
        let max_cutoff = cn_cutoff.max(disp2_cutoff).max(disp3_cutoff);
        let mut bounds = [0_i32; 3];
        for a in 0..3 {
            if flags[a] {
                // Wrapped fractional pair differences have magnitude below one.
                // |T_a| <= R*|reciprocal_row_a|+1 covers every neighbor in skew cells.
                let b = (max_cutoff * inverse.row(a).norm()).ceil() + 1.0;
                if !b.is_finite() || b > f64::from(i32::MAX / 4) {
                    return Err(error("D4 image index overflow"));
                }
                bounds[a] = b as i32;
            }
        }
        let box_count = bounds
            .iter()
            .try_fold(1_u64, |n, &b| n.checked_mul((2 * i64::from(b) + 1) as u64))
            .ok_or_else(|| error("D4 image count overflow"))?;
        if box_count > MAX_CANDIDATE_BOX {
            return Err(error(
                "D4 image plan exceeds device buffer or shader index capacity",
            ));
        }

        // Exact cell-to-cell minimum distance pruning via 3D active-set QP on
        // the SPD Gram matrix G = A^T A. Works for arbitrary triclinic/skew
        // cells and partial (1D/2D) periodicity.
        let gram = cell.transpose() * cell;
        let max_limit = max_cutoff + PRUNE_MARGIN;
        let mut candidates: Vec<(f64, [i32; 3])> = Vec::new();
        for a in -bounds[0]..=bounds[0] {
            for b in -bounds[1]..=bounds[1] {
                for c in -bounds[2]..=bounds[2] {
                    let shift = [a, b, c];
                    let d_min = min_cell_distance(&gram, flags, shift);
                    if shift == [0, 0, 0] || d_min <= max_limit {
                        candidates.push((d_min, shift));
                    }
                }
            }
        }

        // Sort surviving shifts ascending by minimum cell-to-cell distance with
        // the zero shift [0, 0, 0] pinned at index 0. Because d_min is sorted
        // ascending, ATM, CN, and pair stencils are all exact contiguous prefixes
        // [0..atm_images), [0..cn_images), [0..pair_images) regardless of cutoff
        // ordering.
        candidates.sort_by(|&(da, sa), &(db, sb)| {
            (sa != [0, 0, 0])
                .cmp(&(sb != [0, 0, 0]))
                .then_with(|| da.total_cmp(&db))
                .then_with(|| sa.cmp(&sb))
        });

        let count = candidates.len() as u64;
        let metadata_bytes = (s.natoms as u64)
            .checked_mul(16)
            .and_then(|x| count.checked_mul(32).and_then(|y| x.checked_add(y)))
            .ok_or_else(|| error("D4 image buffer size overflow"))?;
        if count > 16_777_216
            || metadata_bytes > byte_limit
            || count
                .checked_mul(s.natoms as u64)
                .is_none_or(|n| n > u64::from(u32::MAX - 64))
        {
            return Err(error(
                "D4 image plan exceeds device buffer or shader index capacity",
            ));
        }
        let images = candidates.len();
        let atm_images = if disp3_cutoff > 0.0 {
            candidates
                .iter()
                .take_while(|&&(d, _)| d <= disp3_cutoff + PRUNE_MARGIN)
                .count()
        } else {
            0
        };
        let cn_images = candidates
            .iter()
            .take_while(|&&(d, _)| d <= cn_cutoff + PRUNE_MARGIN)
            .count();
        let pair_images = candidates
            .iter()
            .take_while(|&&(d, _)| d <= disp2_cutoff + PRUNE_MARGIN)
            .count();
        let interaction_images = pair_images.max(atm_images);

        let mut records = Vec::new();
        records.try_reserve_exact(2 * images).map_err(error)?;
        for &(_, [a, b, c]) in &candidates {
            let v = cell * nalgebra::Vector3::new(f64::from(a), f64::from(b), f64::from(c));
            let xyz = [v.x as f32, v.y as f32, v.z as f32, 0.0];
            if xyz.iter().any(|x| !x.is_finite()) {
                return Err(error("D4 image translation exceeds f32 range"));
            }
            records.push(xyz);
        }
        for &(_, [a, b, c]) in &candidates {
            records.push([
                f32::from_bits(a as u32),
                f32::from_bits(b as u32),
                f32::from_bits(c as u32),
                0.0,
            ]);
        }
        Ok(Self {
            cell: Some(cell),
            periodic: s.periodic,
            records,
            images,
            atm_images,
            cn_images,
            pair_images,
            interaction_images,
        })
    }
    pub fn image_count(&self) -> usize {
        self.images
    }
    pub fn atm_image_count(&self) -> usize {
        self.atm_images
    }
    pub fn cn_image_count(&self) -> usize {
        self.cn_images
    }
    pub fn pair_image_count(&self) -> usize {
        self.pair_images
    }
    pub fn matches(&self, s: &Structure) -> bool {
        self.periodic == s.periodic
            && self.cell
                == s.lattice
                    .as_ref()
                    .filter(|_| s.periodic != PeriodicBoundary::None)
                    .map(|l| l.vectors)
    }
    pub fn packed_cell(&self) -> [[f32; 4]; 3] {
        std::array::from_fn(|a| {
            std::array::from_fn(|b| {
                if b < 3 {
                    self.cell.as_ref().map_or(0.0, |c| c[(b, a)] as f32)
                } else {
                    0.0
                }
            })
        })
    }
}

/// Exact minimum Euclidean distance `min_{df} ||A * (n + df)||` between any
/// point in cell `0` and any point in cell `n`, where `df[k] in [-1, 1]` for
/// periodic axes (`flags[k] == true`) and `df[k] in (-inf, inf)` for
/// non-periodic axes (`flags[k] == false`).
fn min_cell_distance(gram: &Matrix3<f64>, flags: [bool; 3], shift: [i32; 3]) -> f64 {
    if (0..3).all(|k| !flags[k] || shift[k].abs() <= 1) {
        return 0.0;
    }
    let n = [
        f64::from(shift[0]),
        f64::from(shift[1]),
        f64::from(shift[2]),
    ];
    let quad = |x: [f64; 3]| -> f64 {
        let mut sum = 0.0;
        for i in 0..3 {
            for j in 0..3 {
                sum += x[i] * gram[(i, j)] * x[j];
            }
        }
        sum
    };
    const FREE: i8 = 0;
    const PERIODIC_STATES: [i8; 3] = [FREE, -1, 1];
    const OPEN_STATES: [i8; 1] = [FREE];
    let axis_states = |k: usize| -> &[i8] {
        if flags[k] {
            &PERIODIC_STATES
        } else {
            &OPEN_STATES
        }
    };
    let mut best = f64::INFINITY;
    for &s0 in axis_states(0) {
        for &s1 in axis_states(1) {
            for &s2 in axis_states(2) {
                let st = [s0, s1, s2];
                let mut free = [0_usize; 3];
                let mut n_free = 0_usize;
                let mut clamped = [0_usize; 3];
                let mut n_clamped = 0_usize;
                let mut x = [0.0; 3];
                for k in 0..3 {
                    if st[k] == FREE {
                        free[n_free] = k;
                        n_free += 1;
                    } else {
                        clamped[n_clamped] = k;
                        n_clamped += 1;
                        x[k] = n[k] + f64::from(st[k]);
                    }
                }
                let val = match n_free {
                    0 => quad(x),
                    1 => {
                        let p = free[0];
                        let rhs = -(gram[(p, clamped[0])] * x[clamped[0]]
                            + gram[(p, clamped[1])] * x[clamped[1]]);
                        let xp = rhs / gram[(p, p)];
                        let mut dfp = xp - n[p];
                        if flags[p] {
                            if dfp.abs() > 1.0 + 1.0e-12 {
                                continue;
                            }
                            dfp = dfp.clamp(-1.0, 1.0);
                        }
                        x[p] = n[p] + dfp;
                        quad(x)
                    }
                    2 => {
                        let p = free[0];
                        let q = free[1];
                        let c = clamped[0];
                        let rp = -gram[(p, c)] * x[c];
                        let rq = -gram[(q, c)] * x[c];
                        let gpp = gram[(p, p)];
                        let gqq = gram[(q, q)];
                        let gpq = gram[(p, q)];
                        let det = gpp * gqq - gpq * gpq;
                        if det <= 0.0 {
                            continue;
                        }
                        let xp = (gqq * rp - gpq * rq) / det;
                        let xq = (-gpq * rp + gpp * rq) / det;
                        let mut dfp = xp - n[p];
                        let mut dfq = xq - n[q];
                        if flags[p] {
                            if dfp.abs() > 1.0 + 1.0e-12 {
                                continue;
                            }
                            dfp = dfp.clamp(-1.0, 1.0);
                        }
                        if flags[q] {
                            if dfq.abs() > 1.0 + 1.0e-12 {
                                continue;
                            }
                            dfq = dfq.clamp(-1.0, 1.0);
                        }
                        x[p] = n[p] + dfp;
                        x[q] = n[q] + dfq;
                        quad(x)
                    }
                    _ => continue,
                };
                if val < best {
                    best = val;
                }
            }
        }
    }
    if best.is_finite() {
        best.max(0.0).sqrt()
    } else {
        0.0
    }
}

/// Flatten large one-dimensional work sets over two legal dispatch dimensions.
pub(super) fn dispatch(count: u64, max: u32) -> GpuResult<[u32; 3]> {
    if count == 0 || max == 0 || count > u64::from(max) * u64::from(max) {
        return Err(error("D4 dispatch exceeds device dimensions"));
    }
    let x = count.min(u64::from(max)) as u32;
    let y = count.div_ceil(u64::from(x)) as u32;
    Ok([x, y, 1])
}
