//! Geometry kernels shared by D3 and D4 second derivatives.

use mctc::hyperdual::HyperDual;
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::Vector3;

pub use crate::atm::triple_scale;

fn repetitions(structure: &Structure, cutoff: f64) -> Result<[isize; 3], String> {
    if structure.periodic == PeriodicBoundary::None {
        return Ok([0; 3]);
    }
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or("missing periodic lattice")?;
    let lat = mctc::lattice::lattice_array(lattice);
    let flags = mctc::lattice::periodic_flags(structure.periodic);
    let mut rep = mctc::lattice::get_translations(lat.view(), cutoff);
    for axis in 0..3 {
        if !flags[axis] {
            rep[axis] = 0;
        }
    }
    for &r in &rep {
        if r < 0 || r > i32::MAX as isize / 4 {
            return Err("dispersion lattice repetition range overflow".into());
        }
    }
    Ok(rep)
}

pub(crate) fn image_count(structure: &Structure, cutoff: f64) -> Result<u128, String> {
    Ok(repetitions(structure, cutoff)?
        .into_iter()
        .fold(1u128, |n, r| n.saturating_mul(2 * r as u128 + 1)))
}

/// Generate lattice translations `(shift, cartesian)` matching `mctc::lattice::get_lattice_points_cutoff`.
pub fn lattice_translations_with_indices(
    structure: &Structure,
    cutoff: f64,
) -> Result<Vec<([i32; 3], [f64; 3])>, String> {
    if structure.periodic == PeriodicBoundary::None {
        return Ok(vec![([0, 0, 0], [0.0, 0.0, 0.0])]);
    }
    let lattice = structure
        .lattice
        .as_ref()
        .ok_or_else(|| "periodic dispersion structure requires a lattice".to_string())?;
    let rep = repetitions(structure, cutoff)?;
    let count = rep
        .iter()
        .try_fold(1usize, |n, &r| n.checked_mul((2 * r + 1) as usize))
        .ok_or("lattice count overflow")?;
    let mut out = Vec::with_capacity(count);
    for ix in 0..=rep[0] {
        let sx_list: &[isize] = if ix > 0 { &[1, -1] } else { &[1] };
        for iy in 0..=rep[1] {
            let sy_list: &[isize] = if iy > 0 { &[1, -1] } else { &[1] };
            for iz in 0..=rep[2] {
                let sz_list: &[isize] = if iz > 0 { &[1, -1] } else { &[1] };
                for &sx in sx_list {
                    for &sy in sy_list {
                        for &sz in sz_list {
                            let nx = (ix * sx) as i32;
                            let ny = (iy * sy) as i32;
                            let nz = (iz * sz) as i32;
                            let v = lattice.vectors
                                * Vector3::new(f64::from(nx), f64::from(ny), f64::from(nz));
                            out.push(([nx, ny, nz], [v.x, v.y, v.z]));
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Damped ATM angular factor for three edge lengths.
pub fn atm_radial(r: [HyperDual; 3], radius_product: f64, exponent: f64) -> HyperDual {
    let [a, b, c] = r.map(|v| v * v);
    let p = r[0] * r[1] * r[2];
    let inv = p.recip();
    let inv3 = inv * inv * inv;
    let angular = ((a + c - b) * (a - c + b) * (-a + c + b) * 0.375 * inv * inv
        + HyperDual::constant(1.0))
        * inv3;
    let power = exponent / 3.0;
    let value = (radius_product / p.value).powf(power);
    let first = -power * value / p.value;
    let second = -(power + 1.0) * first / p.value;
    let damp = (HyperDual::constant(1.0) + p.compose(value, first, second) * 6.0).recip();
    angular * damp
}
