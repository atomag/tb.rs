use crate::{Error, RegularGrid, Result};
use mctc::env::Real;
use nalgebra::{Matrix3, Vector3};

#[derive(Debug, Clone)]
pub(crate) struct GridDerivatives<'a> {
    grid: &'a RegularGrid,
    axes_inverse: Matrix3<Real>,
}

impl<'a> GridDerivatives<'a> {
    pub fn new(grid: &'a RegularGrid) -> Result<Self> {
        Ok(Self {
            grid,
            axes_inverse: axes_inverse(grid.axes())?,
        })
    }

    pub fn gradient(&self, ix: usize, iy: usize, iz: usize) -> Result<Vector3<Real>> {
        let gradient_q = Vector3::new(
            first_derivative(self.grid, ix, iy, iz, 0)?,
            first_derivative(self.grid, ix, iy, iz, 1)?,
            first_derivative(self.grid, ix, iy, iz, 2)?,
        );
        Ok(self.axes_inverse.transpose() * gradient_q)
    }

    pub fn hessian(&self, ix: usize, iy: usize, iz: usize) -> Result<Matrix3<Real>> {
        let dxx = second_derivative(self.grid, ix, iy, iz, 0)?;
        let dyy = second_derivative(self.grid, ix, iy, iz, 1)?;
        let dzz = second_derivative(self.grid, ix, iy, iz, 2)?;
        let dxy = mixed_derivative(self.grid, ix, iy, iz, 0, 1)?;
        let dxz = mixed_derivative(self.grid, ix, iy, iz, 0, 2)?;
        let dyz = mixed_derivative(self.grid, ix, iy, iz, 1, 2)?;
        let hessian_q = Matrix3::new(dxx, dxy, dxz, dxy, dyy, dyz, dxz, dyz, dzz);
        Ok(self.axes_inverse.transpose() * hessian_q * self.axes_inverse)
    }
}

pub(crate) fn is_interior_grid_point(index: usize, shape: [usize; 3]) -> bool {
    let nz = shape[2];
    let ny = shape[1];
    let ix = index / (ny * nz);
    let rem = index % (ny * nz);
    let iy = rem / nz;
    let iz = rem % nz;
    (shape[0] == 1 || (ix > 0 && ix + 1 < shape[0]))
        && (shape[1] == 1 || (iy > 0 && iy + 1 < shape[1]))
        && (shape[2] == 1 || (iz > 0 && iz + 1 < shape[2]))
}

pub(crate) fn flat_to_grid(index: usize, shape: [usize; 3]) -> (usize, usize, usize) {
    let nz = shape[2];
    let ny = shape[1];
    let ix = index / (ny * nz);
    let rem = index % (ny * nz);
    let iy = rem / nz;
    let iz = rem % nz;
    (ix, iy, iz)
}

pub(crate) fn grid_to_flat(ix: usize, iy: usize, iz: usize, shape: [usize; 3]) -> usize {
    (ix * shape[1] + iy) * shape[2] + iz
}

pub(crate) fn axes_inverse(axes: [[Real; 3]; 3]) -> Result<Matrix3<Real>> {
    let matrix = Matrix3::from_columns(&[
        Vector3::new(axes[0][0], axes[0][1], axes[0][2]),
        Vector3::new(axes[1][0], axes[1][1], axes[1][2]),
        Vector3::new(axes[2][0], axes[2][1], axes[2][2]),
    ]);
    matrix
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("grid axes are singular".to_string()))
}

fn first_derivative(
    grid: &RegularGrid,
    ix: usize,
    iy: usize,
    iz: usize,
    axis: usize,
) -> Result<Real> {
    let shape = grid.shape();
    let coord = [ix, iy, iz];
    if shape[axis] == 1 {
        return Ok(0.0);
    }
    let mut plus = coord;
    let mut minus = coord;
    if coord[axis] == 0 {
        plus[axis] += 1;
        Ok(grid.value(plus[0], plus[1], plus[2])? - grid.value(ix, iy, iz)?)
    } else if coord[axis] + 1 == shape[axis] {
        minus[axis] -= 1;
        Ok(grid.value(ix, iy, iz)? - grid.value(minus[0], minus[1], minus[2])?)
    } else {
        plus[axis] += 1;
        minus[axis] -= 1;
        Ok(
            (grid.value(plus[0], plus[1], plus[2])? - grid.value(minus[0], minus[1], minus[2])?)
                / 2.0,
        )
    }
}

fn second_derivative(
    grid: &RegularGrid,
    ix: usize,
    iy: usize,
    iz: usize,
    axis: usize,
) -> Result<Real> {
    let shape = grid.shape();
    let coord = [ix, iy, iz];
    if shape[axis] < 3 || coord[axis] == 0 || coord[axis] + 1 == shape[axis] {
        return Ok(0.0);
    }
    let mut plus = coord;
    let mut minus = coord;
    plus[axis] += 1;
    minus[axis] -= 1;
    Ok(
        grid.value(plus[0], plus[1], plus[2])? - 2.0 * grid.value(ix, iy, iz)?
            + grid.value(minus[0], minus[1], minus[2])?,
    )
}

fn mixed_derivative(
    grid: &RegularGrid,
    ix: usize,
    iy: usize,
    iz: usize,
    axis_a: usize,
    axis_b: usize,
) -> Result<Real> {
    let shape = grid.shape();
    let coord = [ix, iy, iz];
    if shape[axis_a] < 3
        || shape[axis_b] < 3
        || coord[axis_a] == 0
        || coord[axis_b] == 0
        || coord[axis_a] + 1 == shape[axis_a]
        || coord[axis_b] + 1 == shape[axis_b]
    {
        return Ok(0.0);
    }
    let mut pp = coord;
    let mut pm = coord;
    let mut mp = coord;
    let mut mm = coord;
    pp[axis_a] += 1;
    pp[axis_b] += 1;
    pm[axis_a] += 1;
    pm[axis_b] -= 1;
    mp[axis_a] -= 1;
    mp[axis_b] += 1;
    mm[axis_a] -= 1;
    mm[axis_b] -= 1;
    Ok((grid.value(pp[0], pp[1], pp[2])?
        - grid.value(pm[0], pm[1], pm[2])?
        - grid.value(mp[0], mp[1], mp[2])?
        + grid.value(mm[0], mm[1], mm[2])?)
        / 4.0)
}
