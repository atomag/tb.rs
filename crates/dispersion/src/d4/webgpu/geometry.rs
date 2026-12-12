//! Geometry-only image plan. Pair/ATM/CN evaluation remains device resident.
use super::{error, GpuResult};
use crate::d4::{PeriodicBoundary, Structure};
use nalgebra::{Matrix3, Vector3};

const MAX_CANDIDATE_BOX: u64 = 64_000_000;

// The shader subtracts two coordinates in [-4096, 4096] bohr and a translation.
// Allow for rounding of the differences, translation and squared norm.
pub(super) fn padded_cutoff(radius: f32) -> f32 {
    radius + 16.0 * f32::EPSILON * (8192.0 + radius)
}

/// Open coordinates use unit normals. The input padding only sets the stress volume.
pub(super) fn device_cell(s: &Structure) -> GpuResult<Matrix3<f32>> {
    let invalid = || error("missing or dependent periodic D4 lattice vectors");
    let mut cell = s
        .lattice
        .as_ref()
        .ok_or_else(invalid)?
        .vectors
        .cast::<f32>();
    if matches!(s.periodic, PeriodicBoundary::Chain | PeriodicBoundary::Slab) {
        let a = cell.column(0).try_normalize(0.0).ok_or_else(invalid)?;
        if s.periodic == PeriodicBoundary::Chain {
            let b = a.cross(&Vector3::ith(a.iamin(), 1.0)).normalize();
            cell.set_column(1, &b);
        }
        let normal = a
            .cross(&cell.column(1))
            .try_normalize(0.0)
            .ok_or_else(invalid)?;
        cell.set_column(2, &normal);
    }
    if !cell.iter().all(|x| x.is_finite()) {
        return Err(invalid());
    }
    Ok(cell)
}

/// The memory estimate and plan use the same conservative image limits.
pub(super) fn image_bounds(
    cell: &Matrix3<f32>,
    inverse: &Matrix3<f32>,
    dim: usize,
    max_cutoff: f32,
) -> GpuResult<([i32; 3], u64)> {
    let max_limit = padded_cutoff(max_cutoff);
    // For B = computed inverse, x = B A x + (I - B A) x.
    // Include rounding in the three-term dot products and the residual.
    let residual = (Matrix3::<f32>::identity() - inverse * cell).abs()
        + (inverse.abs() * cell.abs()) * (8.0 * f32::EPSILON);
    let row_error = residual.column_sum();
    let uncertainty = row_error.max();
    if !uncertainty.is_finite() || uncertainty >= 1.0 {
        return Err(error("D4 lattice is ill-conditioned in single precision"));
    }
    let norms = Vector3::from_fn(|i, _| inverse.row(i).norm());
    let width = norms.max() / (1.0 - uncertainty);
    let mut bounds = [0_i32; 3];
    for (a, bound) in bounds.iter_mut().enumerate().take(dim) {
        // Wrapped fractional pair differences have magnitude below one.
        let reach = norms[a] + row_error[a] * width;
        let b = (max_limit * reach * (1.0 + 8.0 * f32::EPSILON)).floor() + 1.0;
        if !b.is_finite() || b >= 16_777_216.0 {
            return Err(error("D4 image index overflow"));
        }
        *bound = b as i32;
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
    Ok((bounds, box_count))
}

pub(super) struct Geometry {
    /// Preserve the original API values for exact equality on updates.
    pub cell: Option<Matrix3<f64>>,
    pub(super) device_cell: Option<Matrix3<f32>>,
    pub(super) inverse: Option<Matrix3<f32>>,
    pub periodic: PeriodicBoundary,
    /// N atom descriptors followed by one translation vector in bohr per image.
    pub records: Vec<[f32; 4]>,
    pub images: usize,
    pub atm_images: usize,
    pub cn_images: usize,
    pub pair_images: usize,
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
                device_cell: None,
                inverse: None,
                periodic: s.periodic,
                records: Vec::new(),
                images: 0,
                atm_images: 0,
                cn_images: 0,
                pair_images: 0,
            });
        }
        let cell = device_cell(s)?;
        let inverse = cell
            .try_inverse()
            .ok_or_else(|| error("singular D4 lattice"))?;
        let dim = mctc::lattice::periodic_flags(s.periodic)
            .into_iter()
            .filter(|&p| p)
            .count();
        let [cn_cutoff, disp2_cutoff, disp3_cutoff] =
            [cn_cutoff, disp2_cutoff, disp3_cutoff].map(|r| r as f32);
        let mut cutoffs = [cn_cutoff, disp2_cutoff, disp3_cutoff];
        cutoffs.sort_unstable_by(f32::total_cmp);
        let (bounds, _) = image_bounds(&cell, &inverse, dim, cutoffs[2])?;
        let limits = cutoffs.map(padded_cutoff);

        // The two opposite shifts have the same separation. Keep one index
        // per pair until packing. Reserve the first record for the origin.
        let capacity = (byte_limit.saturating_sub((s.natoms as u64).saturating_mul(16)) / 16)
            .min(16_777_216)
            .min(u64::from(u32::MAX - 64) / s.natoms.max(1) as u64);
        let too_large = || error("D4 image plan exceeds device buffer or shader index capacity");
        if capacity == 0 {
            return Err(too_large());
        }
        // Three nested cutoffs require only three bins. A full distance sort
        // would use extra memory and O(M log M) work for M accepted images.
        let mut bins = [Vec::new(), Vec::new(), Vec::new()];
        let mut images = 1_usize;
        for a in 0..=bounds[0] {
            let b_min = if a == 0 { 0 } else { -bounds[1] };
            for b in b_min..=bounds[1] {
                let c_min = if a == 0 && b == 0 { 1 } else { -bounds[2] };
                for c in c_min..=bounds[2] {
                    let shift = [a, b, c];
                    let distance = min_cell_distance(&cell, &inverse, dim, shift);
                    if let Some(bin) = limits.iter().position(|&r| distance <= r) {
                        images += 2;
                        if images as u64 > capacity {
                            return Err(too_large());
                        }
                        bins[bin].push(shift);
                    }
                }
            }
        }
        // Each cutoff selects a contiguous prefix, including complete image pairs.
        let prefix = |r: f32| {
            let end = cutoffs.partition_point(|&c| c <= r);
            1 + 2 * bins[..end].iter().map(Vec::len).sum::<usize>()
        };
        let atm_images = if disp3_cutoff > 0.0 {
            prefix(disp3_cutoff)
        } else {
            0
        };
        let cn_images = prefix(cn_cutoff);
        let pair_images = prefix(disp2_cutoff);

        let mut records = Vec::new();
        records
            .try_reserve_exact(s.natoms + images)
            .map_err(error)?;
        records.resize(s.natoms + 1, [0.; 4]);
        for &shift in bins.iter().flatten() {
            let v = cell * Vector3::from(shift.map(|i| i as f32));
            if !v.iter().all(|x| x.is_finite()) {
                return Err(error("D4 image translation exceeds f32 range"));
            }
            records.push([v.x, v.y, v.z, 0.0]);
            records.push([-v.x, -v.y, -v.z, 0.0]);
        }
        Ok(Self {
            cell: s.lattice.as_ref().map(|l| l.vectors),
            device_cell: Some(cell),
            inverse: Some(inverse),
            periodic: s.periodic,
            records,
            images,
            atm_images,
            cn_images,
            pair_images,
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
}

/// Minimize |A (n + df)| for periodic offsets |df| <= 1. Open dimensions
/// have zero minimum separation along their unit normals.
fn min_cell_distance(
    cell: &Matrix3<f32>,
    inverse: &Matrix3<f32>,
    dim: usize,
    shift: [i32; 3],
) -> f32 {
    if shift.iter().all(|i| i.abs() <= 1) {
        return 0.0;
    }
    let n = Vector3::from(shift.map(|i| i as f32));
    if dim == 1 {
        return (n.x - 1.0) * cell.column(0).norm() * (1.0 - 8.0 * f32::EPSILON);
    }

    // Outside the box the closest point lies on a face or an edge.
    // Clamping each edge projection includes both endpoints.
    let mut best = Vector3::zeros();
    let mut best_sq = f32::INFINITY;
    let mut consider = |v: Vector3<f32>| {
        let sq = v.norm_squared();
        if sq < best_sq {
            best = v;
            best_sq = sq;
        }
    };
    let sides: &[f32] = if dim == 3 { &[-1.0, 1.0] } else { &[0.0] };
    for i in 0..dim {
        let j = (i + 1) % dim;
        let k = if dim == 3 { (i + 2) % 3 } else { 2 };
        let axis = cell.column(i);
        let axis_sq = axis.norm_squared();
        for sign in [-1.0, 1.0] {
            if dim == 3 {
                let dual = inverse.row(i).transpose();
                let foot = dual * ((n[i] + sign) / dual.norm_squared());
                let df = inverse * foot - n;
                if df[j].abs() <= 1.0 && df[k].abs() <= 1.0 {
                    consider(foot);
                }
            }
            let side = cell.column(j) * (n[j] + sign);
            for &other in sides {
                let base = side + cell.column(k) * (n[k] + other);
                let t = -axis.dot(&base) / axis_sq;
                consider(base + axis * t.clamp(n[i] - 1.0, n[i] + 1.0));
            }
        }
    }

    // A rounded projection can select the wrong feature in a skew cell.
    // Its unit direction still gives a lower bound by the support of the box.
    // Allow for normalization, dot products and cancellation in the final sum.
    if best_sq == 0.0 {
        return 0.0;
    }
    let direction = best / best_sq.sqrt();
    let mut lower = 0.0;
    let mut scale = 0.0;
    for i in 0..dim {
        let axis = cell.column(i);
        let dot = direction.dot(&axis);
        lower += n[i] * dot - dot.abs();
        scale += (n[i].abs() + 1.0) * axis.abs().sum();
    }
    (lower - 32.0 * f32::EPSILON * scale).max(0.0)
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
