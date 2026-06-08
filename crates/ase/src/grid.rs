use crate::{Atoms, Error, Result};
use mctc::env::Real;
use nalgebra::{Matrix3, Vector3};
use std::io::{BufRead, BufReader, Read, Write};

#[derive(Debug, Clone, PartialEq)]
pub struct RegularGrid {
    origin: [Real; 3],
    axes: [[Real; 3]; 3],
    axes_inverse: Matrix3<Real>,
    voxel_volume: Real,
    shape: [usize; 3],
    values: Vec<Real>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CubeScalarField {
    pub title: String,
    pub comment: String,
    pub atom_numbers: Vec<u8>,
    pub atom_charges: Vec<Real>,
    pub atom_positions: Vec<[Real; 3]>,
    pub grid: RegularGrid,
}

impl RegularGrid {
    pub fn new(
        origin: [Real; 3],
        axes: [[Real; 3]; 3],
        shape: [usize; 3],
        values: Vec<Real>,
    ) -> Result<Self> {
        let expected_len = grid_len(shape)?;
        if values.len() != expected_len {
            return Err(Error::InvalidInput(format!(
                "grid value count {} does not match shape {:?} ({expected_len})",
                values.len(),
                shape
            )));
        }
        ensure_finite3("grid origin", &origin)?;
        for (axis, vector) in axes.iter().enumerate() {
            ensure_finite3(&format!("grid axis {axis}"), vector)?;
        }
        ensure_finite_values("grid values", &values)?;
        let axes_matrix = axes_matrix(axes);
        let voxel_volume = axes_matrix.determinant().abs();
        let axes_inverse = axes_matrix.try_inverse().ok_or_else(|| {
            Error::InvalidInput("grid axes are singular and cannot be sampled".to_string())
        })?;
        Ok(Self {
            origin,
            axes,
            axes_inverse,
            voxel_volume,
            shape,
            values,
        })
    }

    pub fn origin(&self) -> [Real; 3] {
        self.origin
    }

    pub fn axes(&self) -> [[Real; 3]; 3] {
        self.axes
    }

    pub fn shape(&self) -> [usize; 3] {
        self.shape
    }

    pub fn values(&self) -> &[Real] {
        &self.values
    }

    pub fn value(&self, ix: usize, iy: usize, iz: usize) -> Result<Real> {
        if ix >= self.shape[0] || iy >= self.shape[1] || iz >= self.shape[2] {
            return Err(Error::InvalidInput(format!(
                "grid index out of bounds: ({ix}, {iy}, {iz}) for shape {:?}",
                self.shape
            )));
        }
        Ok(self.values[self.index(ix, iy, iz)])
    }

    pub fn point(&self, ix: usize, iy: usize, iz: usize) -> Result<[Real; 3]> {
        if ix >= self.shape[0] || iy >= self.shape[1] || iz >= self.shape[2] {
            return Err(Error::InvalidInput(format!(
                "grid index out of bounds: ({ix}, {iy}, {iz}) for shape {:?}",
                self.shape
            )));
        }
        Ok([
            self.origin[0]
                + ix as Real * self.axes[0][0]
                + iy as Real * self.axes[1][0]
                + iz as Real * self.axes[2][0],
            self.origin[1]
                + ix as Real * self.axes[0][1]
                + iy as Real * self.axes[1][1]
                + iz as Real * self.axes[2][1],
            self.origin[2]
                + ix as Real * self.axes[0][2]
                + iy as Real * self.axes[1][2]
                + iz as Real * self.axes[2][2],
        ])
    }

    pub fn point_flat(&self, index: usize) -> Result<[Real; 3]> {
        if index >= self.values.len() {
            return Err(Error::InvalidInput(format!(
                "grid flat index out of bounds: {index} for length {}",
                self.values.len()
            )));
        }
        let nz = self.shape[2];
        let ny = self.shape[1];
        let ix = index / (ny * nz);
        let rem = index % (ny * nz);
        let iy = rem / nz;
        let iz = rem % nz;
        self.point(ix, iy, iz)
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn voxel_volume(&self) -> Real {
        self.voxel_volume
    }

    pub fn integral(&self) -> Real {
        self.values.iter().sum::<Real>() * self.voxel_volume()
    }

    pub fn integral_where<F>(&self, mut predicate: F) -> Real
    where
        F: FnMut(Real) -> bool,
    {
        self.values
            .iter()
            .copied()
            .filter(|value| predicate(*value))
            .sum::<Real>()
            * self.voxel_volume()
    }

    pub fn min_max(&self) -> Option<(Real, Real)> {
        let mut iter = self.values.iter().copied();
        let first = iter.next()?;
        let mut min = first;
        let mut max = first;
        for value in iter {
            min = min.min(value);
            max = max.max(value);
        }
        Some((min, max))
    }

    pub fn trilinear_sample(&self, point: [Real; 3]) -> Result<Real> {
        ensure_finite3("sample point", &point)?;
        let fractional = self.fractional_grid_coordinates(point)?;
        self.trilinear_sample_fractional(fractional)
    }

    pub fn trilinear_sample_fractional(&self, fractional: [Real; 3]) -> Result<Real> {
        ensure_finite3("fractional sample point", &fractional)?;
        let [nx, ny, nz] = self.shape;
        let dims = [nx, ny, nz];
        let mut lower = [0usize; 3];
        let mut upper = [0usize; 3];
        let mut t = [0.0; 3];

        for axis in 0..3 {
            let max_coord = dims[axis] as Real - 1.0;
            if fractional[axis] < -1.0e-12 || fractional[axis] > max_coord + 1.0e-12 {
                return Err(Error::InvalidInput(format!(
                    "sample coordinate {} is outside grid axis {axis} range [0, {max_coord}]",
                    fractional[axis]
                )));
            }
            let coord = fractional[axis].clamp(0.0, max_coord);
            lower[axis] = coord.floor() as usize;
            upper[axis] = (lower[axis] + 1).min(dims[axis] - 1);
            t[axis] = if upper[axis] == lower[axis] {
                0.0
            } else {
                coord - lower[axis] as Real
            };
        }

        let mut value = 0.0;
        for dx in 0..=1 {
            let wx = if dx == 0 { 1.0 - t[0] } else { t[0] };
            let ix = if dx == 0 { lower[0] } else { upper[0] };
            for dy in 0..=1 {
                let wy = if dy == 0 { 1.0 - t[1] } else { t[1] };
                let iy = if dy == 0 { lower[1] } else { upper[1] };
                for dz in 0..=1 {
                    let wz = if dz == 0 { 1.0 - t[2] } else { t[2] };
                    let iz = if dz == 0 { lower[2] } else { upper[2] };
                    value += wx * wy * wz * self.values[self.index(ix, iy, iz)];
                }
            }
        }
        Ok(value)
    }

    pub fn scale(&self, factor: Real) -> Self {
        let mut grid = self.clone();
        for value in &mut grid.values {
            *value *= factor;
        }
        grid
    }

    pub fn map_values<F>(&self, mut map: F) -> Result<Self>
    where
        F: FnMut(Real) -> Real,
    {
        let values = self.values.iter().copied().map(&mut map).collect();
        Self::new(self.origin, self.axes, self.shape, values)
    }

    pub fn add(&self, other: &Self) -> Result<Self> {
        self.zip_values(other, |left, right| left + right)
    }

    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.zip_values(other, |left, right| left - right)
    }

    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.zip_values(other, |left, right| left * right)
    }

    pub fn div(&self, other: &Self) -> Result<Self> {
        self.ensure_compatible(other)?;
        if let Some((index, value)) = other
            .values
            .iter()
            .copied()
            .enumerate()
            .find(|(_, value)| value.abs() <= 1.0e-15)
        {
            return Err(Error::InvalidInput(format!(
                "grid division denominator at index {index} is too close to zero: {value}"
            )));
        }
        self.zip_values(other, |left, right| left / right)
    }

    pub fn ensure_compatible(&self, other: &Self) -> Result<()> {
        if self.origin != other.origin || self.axes != other.axes || self.shape != other.shape {
            return Err(Error::InvalidInput(
                "grid operation requires matching origin, axes, and shape".to_string(),
            ));
        }
        Ok(())
    }

    pub fn write_cube<W: Write>(
        &self,
        writer: W,
        atoms: &Atoms,
        title: &str,
        comment: &str,
    ) -> Result<()> {
        let grid = tblite::io::cube::CubeGrid {
            origin: self.origin,
            axes: self.axes,
            dims: self.shape,
        };
        tblite::io::cube::write_cube(
            writer,
            atoms.structure(),
            &grid,
            &self.values,
            title,
            comment,
        )
        .map_err(Into::into)
    }

    fn index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (ix * self.shape[1] + iy) * self.shape[2] + iz
    }

    fn fractional_grid_coordinates(&self, point: [Real; 3]) -> Result<[Real; 3]> {
        let delta = Vector3::new(
            point[0] - self.origin[0],
            point[1] - self.origin[1],
            point[2] - self.origin[2],
        );
        let fractional = self.axes_inverse * delta;
        Ok([fractional.x, fractional.y, fractional.z])
    }

    fn zip_values<F>(&self, other: &Self, mut op: F) -> Result<Self>
    where
        F: FnMut(Real, Real) -> Real,
    {
        self.ensure_compatible(other)?;
        let values = self
            .values
            .iter()
            .zip(other.values.iter())
            .map(|(left, right)| op(*left, *right))
            .collect();
        Self::new(self.origin, self.axes, self.shape, values)
    }
}

fn axes_matrix(axes: [[Real; 3]; 3]) -> Matrix3<Real> {
    Matrix3::from_columns(&[
        Vector3::new(axes[0][0], axes[0][1], axes[0][2]),
        Vector3::new(axes[1][0], axes[1][1], axes[1][2]),
        Vector3::new(axes[2][0], axes[2][1], axes[2][2]),
    ])
}

impl CubeScalarField {
    pub fn read<R: Read>(reader: R) -> Result<Self> {
        let mut reader = BufReader::new(reader);
        let title = read_required_line(&mut reader, "cube title")?;
        let comment = read_required_line(&mut reader, "cube comment")?;
        let header = read_required_line(&mut reader, "cube atom/origin header")?;
        let header_tokens = header.split_whitespace().collect::<Vec<_>>();
        if header_tokens.len() < 4 {
            return Err(Error::InvalidInput(
                "cube atom/origin header requires natoms and origin".to_string(),
            ));
        }
        let natoms_signed = parse_i32(header_tokens[0], "cube atom count")?;
        let natoms = natoms_signed.unsigned_abs() as usize;
        let origin = [
            parse_real(header_tokens[1], "cube origin x")?,
            parse_real(header_tokens[2], "cube origin y")?,
            parse_real(header_tokens[3], "cube origin z")?,
        ];

        let mut shape = [0usize; 3];
        let mut axes = [[0.0; 3]; 3];
        for axis in 0..3 {
            let line = read_required_line(&mut reader, "cube grid axis")?;
            let tokens = line.split_whitespace().collect::<Vec<_>>();
            if tokens.len() < 4 {
                return Err(Error::InvalidInput(format!(
                    "cube axis {axis} requires dimension and vector"
                )));
            }
            let dim = parse_i32(tokens[0], "cube axis dimension")?;
            if dim == 0 {
                return Err(Error::InvalidInput(format!(
                    "cube axis {axis} dimension must be non-zero"
                )));
            }
            shape[axis] = dim.unsigned_abs() as usize;
            axes[axis] = [
                parse_real(tokens[1], "cube axis x")?,
                parse_real(tokens[2], "cube axis y")?,
                parse_real(tokens[3], "cube axis z")?,
            ];
        }

        let mut atom_numbers = Vec::with_capacity(natoms);
        let mut atom_charges = Vec::with_capacity(natoms);
        let mut atom_positions = Vec::with_capacity(natoms);
        for atom in 0..natoms {
            let line = read_required_line(&mut reader, "cube atom line")?;
            let tokens = line.split_whitespace().collect::<Vec<_>>();
            if tokens.len() < 5 {
                return Err(Error::InvalidInput(format!(
                    "cube atom line {atom} requires atomic number, charge, and position"
                )));
            }
            let number = parse_i32(tokens[0], "cube atom number")?;
            if !(0..=u8::MAX as i32).contains(&number) {
                return Err(Error::InvalidInput(format!(
                    "cube atom number {number} cannot be represented as u8"
                )));
            }
            atom_numbers.push(number as u8);
            atom_charges.push(parse_real(tokens[1], "cube atom charge")?);
            atom_positions.push([
                parse_real(tokens[2], "cube atom x")?,
                parse_real(tokens[3], "cube atom y")?,
                parse_real(tokens[4], "cube atom z")?,
            ]);
        }

        let expected_len = grid_len(shape)?;
        let mut rest = String::new();
        reader.read_to_string(&mut rest)?;
        let mut values = Vec::with_capacity(expected_len);
        for (index, token) in rest.split_whitespace().enumerate() {
            values.push(parse_real(token, &format!("cube value {index}"))?);
        }
        if values.len() != expected_len {
            return Err(Error::InvalidInput(format!(
                "cube value count {} does not match grid shape {:?} ({expected_len})",
                values.len(),
                shape
            )));
        }

        Ok(Self {
            title,
            comment,
            atom_numbers,
            atom_charges,
            atom_positions,
            grid: RegularGrid::new(origin, axes, shape, values)?,
        })
    }
}

fn grid_len(shape: [usize; 3]) -> Result<usize> {
    if shape.contains(&0) {
        return Err(Error::InvalidInput(
            "grid dimensions must be positive".to_string(),
        ));
    }
    shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| Error::InvalidInput("grid size overflows usize".to_string()))
}

fn ensure_finite3(name: &str, values: &[Real; 3]) -> Result<()> {
    for (index, value) in values.iter().copied().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{name} component {index} is not finite: {value}"
            )));
        }
    }
    Ok(())
}

fn ensure_finite_values(name: &str, values: &[Real]) -> Result<()> {
    if let Some((index, value)) = values
        .iter()
        .copied()
        .enumerate()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(Error::InvalidInput(format!(
            "{name} entry {index} is not finite: {value}"
        )));
    }
    Ok(())
}

fn read_required_line<R: BufRead>(reader: &mut R, name: &str) -> Result<String> {
    let mut line = String::new();
    let nread = reader.read_line(&mut line)?;
    if nread == 0 {
        return Err(Error::InvalidInput(format!(
            "unexpected end of file while reading {name}"
        )));
    }
    Ok(line.trim_end_matches(['\r', '\n']).to_string())
}

fn parse_i32(token: &str, name: &str) -> Result<i32> {
    token.parse::<i32>().map_err(|err| {
        Error::InvalidInput(format!(
            "failed to parse {name} as integer from {token:?}: {err}"
        ))
    })
}

fn parse_real(token: &str, name: &str) -> Result<Real> {
    let value = token.parse::<Real>().map_err(|err| {
        Error::InvalidInput(format!(
            "failed to parse {name} as real from {token:?}: {err}"
        ))
    })?;
    if !value.is_finite() {
        return Err(Error::InvalidInput(format!(
            "{name} is not finite: {value}"
        )));
    }
    Ok(value)
}
