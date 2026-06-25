use mctc::env::Real;
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::Vector3;

use tblite::cutoff::periodic_flags;
use tblite::error::{Error, Result};

pub(super) fn pair_distance(structure: &Structure, i: usize, j: usize) -> Result<Real> {
    let vector = pair_vector(structure, i, j)?;
    Ok(vector.norm())
}

fn pair_vector(structure: &Structure, i: usize, j: usize) -> Result<Vector3<Real>> {
    let delta = structure.positions[i] - structure.positions[j];
    if structure.periodic == PeriodicBoundary::None {
        return Ok(delta);
    }

    let lattice = structure.lattice.as_ref().ok_or_else(|| {
        Error::InvalidInput("periodic sTDA-xTB distances require a lattice".to_string())
    })?;
    if !lattice.volume.is_finite() || lattice.volume <= 0.0 {
        return Err(Error::InvalidInput(
            "periodic sTDA-xTB distances require a finite non-singular lattice".to_string(),
        ));
    }
    let inverse = lattice.vectors.try_inverse().ok_or_else(|| {
        Error::InvalidInput("periodic sTDA-xTB distances require an invertible lattice".to_string())
    })?;

    let frac = inverse * delta;
    let flags = periodic_flags(structure.periodic);
    let (xs, nx) = image_offsets(frac[0], flags[0]);
    let (ys, ny) = image_offsets(frac[1], flags[1]);
    let (zs, nz) = image_offsets(frac[2], flags[2]);

    let mut best = delta;
    let mut best_norm = delta.norm_squared();
    for &ix in &xs[..nx] {
        for &iy in &ys[..ny] {
            for &iz in &zs[..nz] {
                let shift = Vector3::new(ix as Real, iy as Real, iz as Real);
                let candidate = delta - lattice.vectors * shift;
                let norm = candidate.norm_squared();
                if norm < best_norm {
                    best = candidate;
                    best_norm = norm;
                }
            }
        }
    }

    Ok(best)
}

fn image_offsets(value: Real, periodic: bool) -> ([isize; 3], usize) {
    if !periodic {
        return ([0, 0, 0], 1);
    }
    let center = value.round() as isize;
    ([center - 1, center, center + 1], 3)
}
