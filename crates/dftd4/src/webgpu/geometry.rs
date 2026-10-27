//! Geometry-only image plan. Pair/ATM/CN evaluation remains device resident.
use super::{error, GpuResult};
use crate::{PeriodicBoundary, Structure};
use nalgebra::Matrix3;

pub(super) struct Geometry {
    pub cell: Option<Matrix3<f64>>,
    pub periodic: PeriodicBoundary,
    /// Cartesian translation records followed by bitcast integer lattice indices.
    pub records: Vec<[f32; 4]>,
    pub images: usize,
    pub interaction_images: usize,
}
impl Geometry {
    pub fn new(
        s: &Structure,
        cutoff: f64,
        interaction_cutoff: f64,
        byte_limit: u64,
    ) -> GpuResult<Self> {
        if s.periodic == PeriodicBoundary::None {
            return Ok(Self {
                cell: None,
                periodic: s.periodic,
                records: Vec::new(),
                images: 0,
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
        let mut bounds = [0_i32; 3];
        for a in 0..3 {
            if flags[a] {
                // Wrapped fractional pair differences have magnitude below one.
                // |T_a| <= R*|reciprocal_row_a|+1 covers every neighbor in skew cells.
                let b = (cutoff * inverse.row(a).norm()).ceil() + 1.0;
                if !b.is_finite() || b > f64::from(i32::MAX / 4) {
                    return Err(error("D4 image index overflow"));
                }
                bounds[a] = b as i32;
            }
        }
        let count = bounds
            .iter()
            .try_fold(1_u64, |n, &b| n.checked_mul((2 * i64::from(b) + 1) as u64))
            .ok_or_else(|| error("D4 image count overflow"))?;
        let metadata_bytes = (s.natoms as u64)
            .checked_mul(16)
            .and_then(|x| count.checked_mul(32).and_then(|y| x.checked_add(y)))
            .ok_or_else(|| error("D4 image buffer size overflow"))?;
        if count > 16_777_216
            || metadata_bytes > byte_limit
            || count
                .checked_mul(s.natoms as u64)
                .is_none_or(|n| n > u64::from(u32::MAX))
        {
            return Err(error(
                "D4 image plan exceeds device buffer or shader index capacity",
            ));
        }
        let images = count as usize;
        let interaction_bounds: [i32; 3] = std::array::from_fn(|a| {
            if flags[a] {
                (interaction_cutoff * inverse.row(a).norm()).ceil() as i32 + 1
            } else {
                0
            }
        });
        let active = |v: &[i32; 3]| (0..3).all(|a| v[a].abs() <= interaction_bounds[a]);
        let mut indices = Vec::new();
        indices.try_reserve_exact(images).map_err(error)?;
        for a in -bounds[0]..=bounds[0] {
            for b in -bounds[1]..=bounds[1] {
                for c in -bounds[2]..=bounds[2] {
                    indices.push([a, b, c]);
                }
            }
        }
        // A stable prefix limits pair/ATM traversal to its own stencil. The
        // wider CN stencil shares the same translation table without recomputation.
        indices.sort_by_key(|v| !active(v));
        let interaction_images = indices.iter().take_while(|v| active(v)).count();
        let mut records = Vec::new();
        records.try_reserve_exact(2 * images).map_err(error)?;
        for &[a, b, c] in &indices {
            let v = cell * nalgebra::Vector3::new(f64::from(a), f64::from(b), f64::from(c));
            let xyz = [v.x as f32, v.y as f32, v.z as f32, 0.0];
            if xyz.iter().any(|x| !x.is_finite()) {
                return Err(error("D4 image translation exceeds f32 range"));
            }
            records.push(xyz);
        }
        for &[a, b, c] in &indices {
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
            interaction_images,
        })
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

/// Flatten large one-dimensional work sets over two legal dispatch dimensions.
pub(super) fn dispatch(count: u64, max: u32) -> GpuResult<[u32; 3]> {
    if count == 0 || max == 0 || count > u64::from(max) * u64::from(max) {
        return Err(error("D4 dispatch exceeds device dimensions"));
    }
    let x = count.min(u64::from(max)) as u32;
    let y = count.div_ceil(u64::from(x)) as u32;
    Ok([x, y, 1])
}
