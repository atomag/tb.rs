use crate::fft::{fft2_xy, fft3, Complex};
use crate::{Atoms, Error, RegularGrid, Result};
use mctc::env::Real;
use mctc::io::PeriodicBoundary;
use nalgebra::{Matrix3, Vector3};
use std::f64::consts::PI;

pub struct ElectrostaticPotential;

#[derive(Debug, Clone, PartialEq)]
pub enum SurfaceSelection {
    DensityIsovalue { isovalue: Real, tolerance: Real },
    DensityAbove { threshold: Real },
    Mask(Vec<bool>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct MolecularSurfaceAnalysis {
    pub npoints: usize,
    pub min_esp: Real,
    pub max_esp: Real,
    pub average_esp: Real,
    pub variance_esp: Real,
    pub positive_average_esp: Option<Real>,
    pub negative_average_esp: Option<Real>,
    pub polarity_index: Real,
}

impl ElectrostaticPotential {
    /// Build the molecular electrostatic potential from nuclear point charges
    /// and an electron-density grid, all in atomic units.
    ///
    /// Finite systems use the direct Coulomb integral,
    /// `V(r)=sum_A Z_A/|r-R_A| - int rho(r')/|r-r'| dr'`. Fully periodic bulk
    /// systems use a reciprocal-space Poisson solve with the G=0 convention set
    /// to zero; slab and chain boundary conditions need their own Ewald kernels.
    pub fn from_density_and_nuclei(
        template: &RegularGrid,
        atoms: &Atoms,
        electron_density: &RegularGrid,
        nuclear_charges: Option<&[Real]>,
        min_distance_bohr: Real,
    ) -> Result<RegularGrid> {
        if min_distance_bohr <= 0.0 || !min_distance_bohr.is_finite() {
            return Err(Error::InvalidInput(
                "ESP minimum distance must be positive and finite".to_string(),
            ));
        }
        let charges = match nuclear_charges {
            Some(charges) => {
                if charges.len() != atoms.len() {
                    return Err(Error::InvalidInput(format!(
                        "nuclear charge count {} does not match atom count {}",
                        charges.len(),
                        atoms.len()
                    )));
                }
                if charges.iter().any(|value| !value.is_finite()) {
                    return Err(Error::InvalidInput(
                        "nuclear charges must be finite".to_string(),
                    ));
                }
                charges.to_vec()
            }
            None => atoms
                .numbers()
                .into_iter()
                .map(Real::from)
                .collect::<Vec<_>>(),
        };

        if atoms.pbc() != PeriodicBoundary::None {
            return periodic_density_esp(template, atoms, electron_density, &charges);
        }

        let electron_weight = electron_density.voxel_volume();
        let density_sources = (0..electron_density.len())
            .map(|index| electron_density.point_flat(index))
            .collect::<Result<Vec<_>>>()?;
        let mut values = Vec::with_capacity(template.len());
        for index in 0..template.len() {
            let point = template.point_flat(index)?;
            let mut esp = 0.0;
            for (position, &charge) in atoms.positions().iter().zip(charges.iter()) {
                let distance = distance_to_position(point, [position.x, position.y, position.z])
                    .max(min_distance_bohr);
                esp += charge / distance;
            }
            for (&source, &rho) in density_sources.iter().zip(electron_density.values().iter()) {
                if rho == 0.0 {
                    continue;
                }
                let distance = distance_to_position(point, source).max(min_distance_bohr);
                esp -= rho * electron_weight / distance;
            }
            values.push(esp);
        }

        RegularGrid::new(template.origin(), template.axes(), template.shape(), values)
    }

    pub fn from_point_charges(
        template: &RegularGrid,
        atoms: &Atoms,
        charges: &[Real],
        min_distance_bohr: Real,
    ) -> Result<RegularGrid> {
        if charges.len() != atoms.len() {
            return Err(Error::InvalidInput(format!(
                "ESP charge count {} does not match atom count {}",
                charges.len(),
                atoms.len()
            )));
        }
        if min_distance_bohr <= 0.0 || !min_distance_bohr.is_finite() {
            return Err(Error::InvalidInput(
                "ESP minimum distance must be positive and finite".to_string(),
            ));
        }
        if charges.iter().any(|value| !value.is_finite()) {
            return Err(Error::InvalidInput(
                "ESP point charges must be finite".to_string(),
            ));
        }

        let mut values = Vec::with_capacity(template.len());
        for index in 0..template.len() {
            let point = template.point_flat(index)?;
            let mut esp = 0.0;
            for (position, &charge) in atoms.positions().iter().zip(charges.iter()) {
                let dx = point[0] - position.x;
                let dy = point[1] - position.y;
                let dz = point[2] - position.z;
                let distance = (dx * dx + dy * dy + dz * dz).sqrt().max(min_distance_bohr);
                esp += charge / distance;
            }
            values.push(esp);
        }

        RegularGrid::new(template.origin(), template.axes(), template.shape(), values)
    }
}

fn periodic_density_esp(
    template: &RegularGrid,
    atoms: &Atoms,
    electron_density: &RegularGrid,
    nuclear_charges: &[Real],
) -> Result<RegularGrid> {
    let potential = match atoms.pbc() {
        PeriodicBoundary::Bulk => {
            bulk_poisson_potential_grid(atoms, electron_density, nuclear_charges)?
        }
        PeriodicBoundary::Slab => {
            slab_poisson_potential_grid(atoms, electron_density, nuclear_charges)?
        }
        PeriodicBoundary::Chain => {
            return Err(Error::InvalidInput(
                "periodic density ESP for Chain cells needs a 1D Ewald kernel".to_string(),
            ));
        }
        PeriodicBoundary::None => {
            return Err(Error::InvalidInput(
                "periodic density ESP called for a non-periodic system".to_string(),
            ));
        }
    };
    if template.ensure_compatible(electron_density).is_ok() {
        return Ok(potential);
    }

    let sampler = PeriodicGridSampler::new(&potential, pbc_axes(atoms.pbc()))?;
    let mut values = Vec::with_capacity(template.len());
    for index in 0..template.len() {
        values.push(sampler.sample(&potential, template.point_flat(index)?)?);
    }
    RegularGrid::new(template.origin(), template.axes(), template.shape(), values)
}

fn bulk_poisson_potential_grid(
    atoms: &Atoms,
    electron_density: &RegularGrid,
    nuclear_charges: &[Real],
) -> Result<RegularGrid> {
    let cell = validate_bulk_density_cell(atoms, electron_density)?;
    let shape = electron_density.shape();
    let voxel = electron_density.voxel_volume();
    let mut charge_density = electron_density
        .values()
        .iter()
        .map(|&rho| -rho)
        .collect::<Vec<_>>();
    deposit_nuclear_charges_cic(
        &mut charge_density,
        electron_density,
        atoms,
        nuclear_charges,
        voxel,
        [true, true, true],
    )?;

    let mean_charge_density = charge_density.iter().sum::<Real>() / charge_density.len() as Real;
    for value in &mut charge_density {
        *value -= mean_charge_density;
    }

    let mut reciprocal = charge_density
        .iter()
        .map(|&rho| Complex::new(rho, 0.0))
        .collect::<Vec<_>>();
    fft3(&mut reciprocal, shape, false)?;

    let reciprocal_cell = cell
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("periodic ESP cell is singular".to_string()))?
        .transpose()
        * (2.0 * PI);
    let b0 = reciprocal_cell.column(0).into_owned();
    let b1 = reciprocal_cell.column(1).into_owned();
    let b2 = reciprocal_cell.column(2).into_owned();
    let [nx, ny, nz] = shape;
    for ix in 0..nx {
        let mx = fft_mode(ix, nx);
        for iy in 0..ny {
            let my = fft_mode(iy, ny);
            for iz in 0..nz {
                let mz = fft_mode(iz, nz);
                let index = grid_index(ix, iy, iz, shape);
                let g = b0 * mx + b1 * my + b2 * mz;
                let g2 = g.dot(&g);
                reciprocal[index] = if g2 <= 1.0e-24 {
                    Complex::zero()
                } else {
                    reciprocal[index].scale(4.0 * PI / g2)
                };
            }
        }
    }
    fft3(&mut reciprocal, shape, true)?;

    let values = reciprocal.into_iter().map(|value| value.re).collect();
    RegularGrid::new(
        electron_density.origin(),
        electron_density.axes(),
        electron_density.shape(),
        values,
    )
}

fn slab_poisson_potential_grid(
    atoms: &Atoms,
    electron_density: &RegularGrid,
    nuclear_charges: &[Real],
) -> Result<RegularGrid> {
    let cell = validate_slab_density_cell(atoms, electron_density)?;
    let shape = electron_density.shape();
    let voxel = electron_density.voxel_volume();
    let mut charge_density = electron_density
        .values()
        .iter()
        .map(|&rho| -rho)
        .collect::<Vec<_>>();
    deposit_nuclear_charges_cic(
        &mut charge_density,
        electron_density,
        atoms,
        nuclear_charges,
        voxel,
        [true, true, false],
    )?;

    let net_charge = charge_density.iter().sum::<Real>() * voxel;
    let charge_scale = charge_density.iter().map(|value| value.abs()).sum::<Real>() * voxel;
    if net_charge.abs() > 1.0e-8 * charge_scale.max(1.0) {
        return Err(Error::InvalidInput(format!(
            "slab ESP requires a neutral cell; net charge is {net_charge:.6e} e"
        )));
    }

    let mut rho_gz = charge_density
        .iter()
        .map(|&rho| Complex::new(rho, 0.0))
        .collect::<Vec<_>>();
    fft2_xy(&mut rho_gz, shape, false)?;

    let reciprocal_cell = cell
        .try_inverse()
        .ok_or_else(|| Error::InvalidInput("slab ESP cell is singular".to_string()))?
        .transpose()
        * (2.0 * PI);
    let b0 = reciprocal_cell.column(0).into_owned();
    let b1 = reciprocal_cell.column(1).into_owned();
    let z_axis = Vector3::new(
        electron_density.axes()[2][0],
        electron_density.axes()[2][1],
        electron_density.axes()[2][2],
    );
    let dz = z_axis.norm();
    if dz <= 0.0 || !dz.is_finite() {
        return Err(Error::InvalidInput(
            "slab ESP requires a finite non-zero z grid spacing".to_string(),
        ));
    }

    let [nx, ny, nz] = shape;
    let mut phi_gz = vec![Complex::zero(); rho_gz.len()];
    for ix in 0..nx {
        let mx = fft_mode(ix, nx);
        for iy in 0..ny {
            let my = fft_mode(iy, ny);
            let g = b0 * mx + b1 * my;
            let gnorm = g.norm();
            for iz in 0..nz {
                let mut sum = Complex::zero();
                let z = iz as Real * dz;
                for source_z in 0..nz {
                    let z_source = source_z as Real * dz;
                    let separation = (z - z_source).abs();
                    let weight = if gnorm > 1.0e-12 {
                        2.0 * PI / gnorm * (-gnorm * separation).exp() * dz
                    } else {
                        -2.0 * PI * separation * dz
                    };
                    let source = rho_gz[grid_index(ix, iy, source_z, shape)];
                    sum.re += source.re * weight;
                    sum.im += source.im * weight;
                }
                phi_gz[grid_index(ix, iy, iz, shape)] = sum;
            }
        }
    }
    fft2_xy(&mut phi_gz, shape, true)?;

    let values = phi_gz.into_iter().map(|value| value.re).collect();
    RegularGrid::new(
        electron_density.origin(),
        electron_density.axes(),
        electron_density.shape(),
        values,
    )
}

fn validate_bulk_density_cell(atoms: &Atoms, grid: &RegularGrid) -> Result<Matrix3<Real>> {
    if atoms.pbc() != PeriodicBoundary::Bulk {
        return Err(Error::InvalidInput(
            "periodic density ESP currently supports fully periodic Bulk cells; Chain and Slab need 1D/2D Ewald kernels".to_string(),
        ));
    }
    let cell = atoms.cell().copied().ok_or_else(|| {
        Error::InvalidInput("periodic density ESP requires an atomic cell".to_string())
    })?;
    let grid_cell = grid_cell_matrix(grid);
    let scale = matrix_max_abs(&cell).max(1.0);
    let mismatch = matrix_max_abs(&(cell - grid_cell)) / scale;
    if mismatch > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "density grid cell does not match atomic cell for periodic ESP: relative mismatch {mismatch:.3e}"
        )));
    }
    Ok(cell)
}

fn validate_slab_density_cell(atoms: &Atoms, grid: &RegularGrid) -> Result<Matrix3<Real>> {
    if atoms.pbc() != PeriodicBoundary::Slab {
        return Err(Error::InvalidInput(
            "slab density ESP requires PeriodicBoundary::Slab".to_string(),
        ));
    }
    let cell = atoms.cell().copied().ok_or_else(|| {
        Error::InvalidInput("slab density ESP requires an atomic cell".to_string())
    })?;
    let grid_cell = grid_cell_matrix(grid);
    let scale = matrix_max_abs(&cell).max(1.0);
    let mismatch = matrix_max_abs(&(cell - grid_cell)) / scale;
    if mismatch > 1.0e-8 {
        return Err(Error::InvalidInput(format!(
            "density grid cell does not match slab cell for periodic ESP: relative mismatch {mismatch:.3e}"
        )));
    }
    let a = cell.column(0).into_owned();
    let b = cell.column(1).into_owned();
    let c = cell.column(2).into_owned();
    let ac = a.dot(&c).abs() / (a.norm() * c.norm()).max(1.0e-30);
    let bc = b.dot(&c).abs() / (b.norm() * c.norm()).max(1.0e-30);
    if ac > 1.0e-8 || bc > 1.0e-8 {
        return Err(Error::InvalidInput(
            "slab density ESP requires the non-periodic cell axis to be perpendicular to the slab plane".to_string(),
        ));
    }
    Ok(cell)
}

fn deposit_nuclear_charges_cic(
    charge_density: &mut [Real],
    grid: &RegularGrid,
    atoms: &Atoms,
    nuclear_charges: &[Real],
    voxel: Real,
    periodic_axes: [bool; 3],
) -> Result<()> {
    let axes_inverse = axes_matrix(grid.axes()).try_inverse().ok_or_else(|| {
        Error::InvalidInput("periodic ESP density grid axes are singular".to_string())
    })?;
    let origin = Vector3::new(grid.origin()[0], grid.origin()[1], grid.origin()[2]);
    let shape = grid.shape();
    for (position, &charge) in atoms.positions().iter().zip(nuclear_charges.iter()) {
        if charge == 0.0 {
            continue;
        }
        let fractional = axes_inverse * (position.coords - origin);
        let xw = axis_weights(fractional.x, shape[0], periodic_axes[0])?;
        let yw = axis_weights(fractional.y, shape[1], periodic_axes[1])?;
        let zw = axis_weights(fractional.z, shape[2], periodic_axes[2])?;
        for &(ix, wx) in &xw {
            for &(iy, wy) in &yw {
                for &(iz, wz) in &zw {
                    charge_density[grid_index(ix, iy, iz, shape)] += charge * wx * wy * wz / voxel;
                }
            }
        }
    }
    Ok(())
}

struct PeriodicGridSampler {
    axes_inverse: Matrix3<Real>,
    origin: Vector3<Real>,
    shape: [usize; 3],
    periodic_axes: [bool; 3],
}

impl PeriodicGridSampler {
    fn new(grid: &RegularGrid, periodic_axes: [bool; 3]) -> Result<Self> {
        Ok(Self {
            axes_inverse: axes_matrix(grid.axes()).try_inverse().ok_or_else(|| {
                Error::InvalidInput("periodic ESP grid axes are singular".to_string())
            })?,
            origin: Vector3::new(grid.origin()[0], grid.origin()[1], grid.origin()[2]),
            shape: grid.shape(),
            periodic_axes,
        })
    }

    fn sample(&self, grid: &RegularGrid, point: [Real; 3]) -> Result<Real> {
        let point = Vector3::new(point[0], point[1], point[2]);
        let fractional = self.axes_inverse * (point - self.origin);
        let xw = axis_weights(fractional.x, self.shape[0], self.periodic_axes[0])?;
        let yw = axis_weights(fractional.y, self.shape[1], self.periodic_axes[1])?;
        let zw = axis_weights(fractional.z, self.shape[2], self.periodic_axes[2])?;
        let mut value = 0.0;
        for &(ix, wx) in &xw {
            for &(iy, wy) in &yw {
                for &(iz, wz) in &zw {
                    value += wx * wy * wz * grid.values()[grid_index(ix, iy, iz, self.shape)];
                }
            }
        }
        Ok(value)
    }
}

fn axis_weights(coord: Real, dim: usize, periodic: bool) -> Result<[(usize, Real); 2]> {
    if periodic {
        Ok(periodic_axis_weights(coord, dim))
    } else {
        nonperiodic_axis_weights(coord, dim)
    }
}

fn periodic_axis_weights(coord: Real, dim: usize) -> [(usize, Real); 2] {
    if dim == 1 {
        return [(0, 1.0), (0, 0.0)];
    }
    let lower_float = coord.floor();
    let t = coord - lower_float;
    let lower = wrap_index(lower_float as isize, dim);
    let upper = wrap_index(lower_float as isize + 1, dim);
    [(lower, 1.0 - t), (upper, t)]
}

fn nonperiodic_axis_weights(coord: Real, dim: usize) -> Result<[(usize, Real); 2]> {
    if !coord.is_finite() {
        return Err(Error::InvalidInput(
            "non-periodic grid coordinate must be finite".to_string(),
        ));
    }
    if dim == 1 {
        return Ok([(0, 1.0), (0, 0.0)]);
    }
    let max_coord = dim as Real - 1.0;
    if coord < -1.0e-10 || coord > max_coord + 1.0e-10 {
        return Err(Error::InvalidInput(format!(
            "sample coordinate {coord} is outside non-periodic grid range [0, {max_coord}]"
        )));
    }
    let coord = coord.clamp(0.0, max_coord);
    let lower = coord.floor() as usize;
    let upper = (lower + 1).min(dim - 1);
    let t = if upper == lower {
        0.0
    } else {
        coord - lower as Real
    };
    Ok([(lower, 1.0 - t), (upper, t)])
}

fn pbc_axes(pbc: PeriodicBoundary) -> [bool; 3] {
    match pbc {
        PeriodicBoundary::None => [false, false, false],
        PeriodicBoundary::Chain => [true, false, false],
        PeriodicBoundary::Slab => [true, true, false],
        PeriodicBoundary::Bulk => [true, true, true],
    }
}

fn wrap_index(index: isize, dim: usize) -> usize {
    index.rem_euclid(dim as isize) as usize
}

fn fft_mode(index: usize, dim: usize) -> Real {
    if index <= dim / 2 {
        index as Real
    } else {
        index as Real - dim as Real
    }
}

fn grid_cell_matrix(grid: &RegularGrid) -> Matrix3<Real> {
    let axes = grid.axes();
    let shape = grid.shape();
    Matrix3::from_columns(&[
        Vector3::new(axes[0][0], axes[0][1], axes[0][2]) * shape[0] as Real,
        Vector3::new(axes[1][0], axes[1][1], axes[1][2]) * shape[1] as Real,
        Vector3::new(axes[2][0], axes[2][1], axes[2][2]) * shape[2] as Real,
    ])
}

fn axes_matrix(axes: [[Real; 3]; 3]) -> Matrix3<Real> {
    Matrix3::from_columns(&[
        Vector3::new(axes[0][0], axes[0][1], axes[0][2]),
        Vector3::new(axes[1][0], axes[1][1], axes[1][2]),
        Vector3::new(axes[2][0], axes[2][1], axes[2][2]),
    ])
}

fn matrix_max_abs(matrix: &Matrix3<Real>) -> Real {
    matrix
        .iter()
        .fold(0.0, |max_value, value| max_value.max(value.abs()))
}

fn grid_index(ix: usize, iy: usize, iz: usize, shape: [usize; 3]) -> usize {
    (ix * shape[1] + iy) * shape[2] + iz
}

fn distance_to_position(point: [Real; 3], position: [Real; 3]) -> Real {
    let dx = point[0] - position[0];
    let dy = point[1] - position[1];
    let dz = point[2] - position[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

impl MolecularSurfaceAnalysis {
    pub fn from_esp_and_density(
        esp: &RegularGrid,
        density: &RegularGrid,
        selection: SurfaceSelection,
    ) -> Result<Self> {
        esp.ensure_compatible(density)?;
        let mask = surface_mask(density, selection)?;
        let mut npoints = 0usize;
        let mut min_esp = Real::INFINITY;
        let mut max_esp = Real::NEG_INFINITY;
        let mut sum = 0.0;
        let mut sumsq = 0.0;
        let mut positive_sum = 0.0;
        let mut positive_count = 0usize;
        let mut negative_sum = 0.0;
        let mut negative_count = 0usize;

        for (&keep, &value) in mask.iter().zip(esp.values().iter()) {
            if !keep {
                continue;
            }
            npoints += 1;
            min_esp = min_esp.min(value);
            max_esp = max_esp.max(value);
            sum += value;
            sumsq += value * value;
            if value > 0.0 {
                positive_sum += value;
                positive_count += 1;
            } else if value < 0.0 {
                negative_sum += value;
                negative_count += 1;
            }
        }
        if npoints == 0 {
            return Err(Error::InvalidInput(
                "surface selection did not match any grid points".to_string(),
            ));
        }

        let average_esp = sum / npoints as Real;
        let variance_esp = (sumsq / npoints as Real - average_esp * average_esp).max(0.0);

        Ok(Self {
            npoints,
            min_esp,
            max_esp,
            average_esp,
            variance_esp,
            positive_average_esp: (positive_count > 0)
                .then_some(positive_sum / positive_count as Real),
            negative_average_esp: (negative_count > 0)
                .then_some(negative_sum / negative_count as Real),
            polarity_index: variance_esp.sqrt(),
        })
    }
}

fn surface_mask(density: &RegularGrid, selection: SurfaceSelection) -> Result<Vec<bool>> {
    match selection {
        SurfaceSelection::DensityIsovalue {
            isovalue,
            tolerance,
        } => {
            if !isovalue.is_finite() || tolerance < 0.0 || !tolerance.is_finite() {
                return Err(Error::InvalidInput(
                    "density isovalue selection requires finite isovalue and non-negative tolerance"
                        .to_string(),
                ));
            }
            Ok(density
                .values()
                .iter()
                .map(|value| (*value - isovalue).abs() <= tolerance)
                .collect())
        }
        SurfaceSelection::DensityAbove { threshold } => {
            if !threshold.is_finite() {
                return Err(Error::InvalidInput(
                    "density threshold must be finite".to_string(),
                ));
            }
            Ok(density
                .values()
                .iter()
                .map(|value| *value >= threshold)
                .collect())
        }
        SurfaceSelection::Mask(mask) => {
            if mask.len() != density.len() {
                return Err(Error::InvalidInput(format!(
                    "surface mask length {} does not match grid length {}",
                    mask.len(),
                    density.len()
                )));
            }
            Ok(mask)
        }
    }
}
