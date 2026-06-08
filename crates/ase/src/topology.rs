use crate::grid_derivatives::{
    axes_inverse, flat_to_grid, grid_to_flat, is_interior_grid_point, GridDerivatives,
};
use crate::{Error, RegularGrid, Result};
use mctc::env::Real;
use nalgebra::{Matrix3, SymmetricEigen, Vector3};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CriticalPointKind {
    Nuclear,
    Bond,
    Ring,
    Cage,
    Degenerate,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CriticalPointSearchSettings {
    pub gradient_tolerance: Real,
    pub min_value: Real,
}

impl Default for CriticalPointSearchSettings {
    fn default() -> Self {
        Self {
            gradient_tolerance: 1.0e-5,
            min_value: 0.0,
        }
    }
}

impl CriticalPointSearchSettings {
    pub fn with_gradient_tolerance(mut self, tolerance: Real) -> Self {
        self.gradient_tolerance = tolerance;
        self
    }

    pub fn with_min_value(mut self, min_value: Real) -> Self {
        self.min_value = min_value;
        self
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CriticalPoint {
    pub index: usize,
    pub grid_index: [usize; 3],
    pub position: [Real; 3],
    pub value: Real,
    pub gradient_norm: Real,
    pub laplacian: Real,
    pub hessian_eigenvalues: [Real; 3],
    pub kind: CriticalPointKind,
}

#[derive(Debug, Clone, PartialEq)]
pub struct QtaimTopology {
    critical_points: Vec<CriticalPoint>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BaderBasin {
    pub id: usize,
    pub maximum_index: usize,
    pub maximum_position: [Real; 3],
    pub maximum_value: Real,
    pub voxel_count: usize,
    pub integrated_density: Real,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BaderAnalysis {
    assignments: Vec<usize>,
    basins: Vec<BaderBasin>,
}

impl QtaimTopology {
    pub fn from_density(
        density: &RegularGrid,
        settings: CriticalPointSearchSettings,
    ) -> Result<Self> {
        if settings.gradient_tolerance < 0.0 || !settings.gradient_tolerance.is_finite() {
            return Err(Error::InvalidInput(
                "critical-point gradient tolerance must be non-negative and finite".to_string(),
            ));
        }
        if !settings.min_value.is_finite() {
            return Err(Error::InvalidInput(
                "critical-point minimum value must be finite".to_string(),
            ));
        }

        let derivatives = GridDerivatives::new(density)?;
        let axes_inverse = axes_inverse(density.axes())?;
        let duplicate_tolerance = duplicate_position_tolerance(density);
        let shape = density.shape();
        let mut critical_points = Vec::new();
        for index in 0..density.len() {
            if !is_interior_grid_point(index, shape) {
                continue;
            }
            let (ix, iy, iz) = flat_to_grid(index, shape);
            let value = density.value(ix, iy, iz)?;
            if value < settings.min_value {
                continue;
            }
            let gradient = derivatives.gradient(ix, iy, iz)?;
            let gradient_norm = gradient.norm();
            let hessian = derivatives.hessian(ix, iy, iz)?;
            let Some(candidate) = refine_critical_point(
                density,
                index,
                [ix, iy, iz],
                value,
                gradient,
                gradient_norm,
                hessian,
                &axes_inverse,
                settings,
            )?
            else {
                continue;
            };
            push_unique_critical_point(&mut critical_points, candidate, duplicate_tolerance);
        }
        Ok(Self { critical_points })
    }

    pub fn critical_points(&self) -> &[CriticalPoint] {
        &self.critical_points
    }

    pub fn points_of_kind(&self, kind: CriticalPointKind) -> Vec<&CriticalPoint> {
        self.critical_points
            .iter()
            .filter(|point| point.kind == kind)
            .collect()
    }
}

struct CriticalPointSeed {
    index: usize,
    grid_index: [usize; 3],
    grid_position: Vector3<Real>,
    hessian: Matrix3<Real>,
}

fn refine_critical_point(
    density: &RegularGrid,
    index: usize,
    grid_index: [usize; 3],
    value: Real,
    gradient: Vector3<Real>,
    gradient_norm: Real,
    hessian: Matrix3<Real>,
    axes_inverse: &Matrix3<Real>,
    settings: CriticalPointSearchSettings,
) -> Result<Option<CriticalPoint>> {
    let [ix, iy, iz] = grid_index;
    let point = density.point(ix, iy, iz)?;
    let seed = CriticalPointSeed {
        index,
        grid_index,
        grid_position: Vector3::new(point[0], point[1], point[2]),
        hessian,
    };
    if gradient_norm <= settings.gradient_tolerance {
        return Ok(Some(critical_point_from_refined_seed(
            &seed,
            seed.grid_position,
            value,
            gradient_norm,
        )));
    }

    let Some(inverse_hessian) = hessian.try_inverse() else {
        return Ok(None);
    };
    let displacement = -(inverse_hessian * gradient);
    if displacement.iter().any(|component| !component.is_finite()) {
        return Ok(None);
    }
    let fractional_displacement = axes_inverse * displacement;
    if fractional_displacement
        .iter()
        .any(|component| component.abs() > 0.75)
    {
        return Ok(None);
    }

    let refined_gradient = gradient + hessian * displacement;
    let refined_gradient_norm = refined_gradient.norm();
    if refined_gradient_norm > settings.gradient_tolerance {
        return Ok(None);
    }
    let refined_value =
        value + gradient.dot(&displacement) + 0.5 * displacement.dot(&(hessian * displacement));
    if refined_value < settings.min_value || !refined_value.is_finite() {
        return Ok(None);
    }

    Ok(Some(critical_point_from_refined_seed(
        &seed,
        seed.grid_position + displacement,
        refined_value,
        refined_gradient_norm,
    )))
}

fn critical_point_from_refined_seed(
    seed: &CriticalPointSeed,
    position: Vector3<Real>,
    value: Real,
    gradient_norm: Real,
) -> CriticalPoint {
    let hessian_eigenvalues = sorted_eigenvalues(seed.hessian);
    CriticalPoint {
        index: seed.index,
        grid_index: seed.grid_index,
        position: [position.x, position.y, position.z],
        value,
        gradient_norm,
        laplacian: seed.hessian.trace(),
        hessian_eigenvalues,
        kind: classify_critical_point(hessian_eigenvalues),
    }
}

fn push_unique_critical_point(
    critical_points: &mut Vec<CriticalPoint>,
    candidate: CriticalPoint,
    tolerance: Real,
) {
    let tolerance2 = tolerance * tolerance;
    if let Some(existing) = critical_points.iter_mut().find(|point| {
        point.kind == candidate.kind
            && distance_squared(point.position, candidate.position) <= tolerance2
    }) {
        if candidate.gradient_norm < existing.gradient_norm {
            *existing = candidate;
        }
    } else {
        critical_points.push(candidate);
    }
}

fn distance_squared(left: [Real; 3], right: [Real; 3]) -> Real {
    (0..3)
        .map(|axis| {
            let delta = left[axis] - right[axis];
            delta * delta
        })
        .sum()
}

fn duplicate_position_tolerance(density: &RegularGrid) -> Real {
    density
        .axes()
        .iter()
        .map(|axis| Vector3::new(axis[0], axis[1], axis[2]).norm())
        .filter(|length| *length > 0.0)
        .fold(Real::INFINITY, Real::min)
        .max(1.0)
        * 1.0e-7
}

impl BaderAnalysis {
    pub fn from_density(density: &RegularGrid) -> Result<Self> {
        let shape = density.shape();
        let mut maximum_for_voxel = vec![usize::MAX; density.len()];
        for index in 0..density.len() {
            assign_maximum(density, shape, index, &mut maximum_for_voxel)?;
        }

        let mut basin_ids = HashMap::new();
        let mut assignments = vec![0usize; density.len()];
        for (index, &maximum) in maximum_for_voxel.iter().enumerate() {
            let next_id = basin_ids.len();
            let basin_id = *basin_ids.entry(maximum).or_insert(next_id);
            assignments[index] = basin_id;
        }

        let mut basins = basin_ids
            .iter()
            .map(|(&maximum, &id)| {
                let (ix, iy, iz) = flat_to_grid(maximum, shape);
                Ok(BaderBasin {
                    id,
                    maximum_index: maximum,
                    maximum_position: density.point(ix, iy, iz)?,
                    maximum_value: density.value(ix, iy, iz)?,
                    voxel_count: 0,
                    integrated_density: 0.0,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        basins.sort_by_key(|basin| basin.id);

        let voxel = density.voxel_volume();
        for (index, &basin_id) in assignments.iter().enumerate() {
            basins[basin_id].voxel_count += 1;
            basins[basin_id].integrated_density += density.values()[index] * voxel;
        }

        Ok(Self {
            assignments,
            basins,
        })
    }

    pub fn assignments(&self) -> &[usize] {
        &self.assignments
    }

    pub fn basins(&self) -> &[BaderBasin] {
        &self.basins
    }
}

fn assign_maximum(
    density: &RegularGrid,
    shape: [usize; 3],
    start: usize,
    maximum_for_voxel: &mut [usize],
) -> Result<usize> {
    if maximum_for_voxel[start] != usize::MAX {
        return Ok(maximum_for_voxel[start]);
    }
    let mut current = start;
    let mut path = Vec::new();
    let mut guard = 0usize;
    let maximum = loop {
        guard += 1;
        if guard > density.len() {
            return Err(Error::InvalidInput(
                "Bader ascent did not converge to a density maximum".to_string(),
            ));
        }
        if maximum_for_voxel[current] != usize::MAX {
            break maximum_for_voxel[current];
        }
        path.push(current);
        let best = best_ascent_neighbor(density, shape, current);
        if best == current {
            break current;
        }
        current = best;
    };
    for index in path {
        maximum_for_voxel[index] = maximum;
    }
    Ok(maximum)
}

fn best_ascent_neighbor(density: &RegularGrid, shape: [usize; 3], index: usize) -> usize {
    let mut best = index;
    let mut best_value = density.values()[index];
    for_each_neighbor_index(index, shape, |neighbor| {
        let value = density.values()[neighbor];
        if value > best_value + 1.0e-14 || (value == best_value && neighbor < best) {
            best = neighbor;
            best_value = value;
        }
    });
    best
}

fn for_each_neighbor_index<F>(index: usize, shape: [usize; 3], mut visit: F)
where
    F: FnMut(usize),
{
    let (ix, iy, iz) = flat_to_grid(index, shape);
    let coords = [ix, iy, iz];
    for dx in -1isize..=1 {
        for dy in -1isize..=1 {
            for dz in -1isize..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                let delta = [dx, dy, dz];
                let mut next = [0usize; 3];
                let mut valid = true;
                for axis in 0..3 {
                    if shape[axis] == 1 {
                        if delta[axis] != 0 {
                            valid = false;
                            break;
                        }
                        next[axis] = 0;
                        continue;
                    }
                    let value = coords[axis] as isize + delta[axis];
                    if value < 0 || value >= shape[axis] as isize {
                        valid = false;
                        break;
                    }
                    next[axis] = value as usize;
                }
                if valid {
                    visit(grid_to_flat(next[0], next[1], next[2], shape));
                }
            }
        }
    }
}

fn sorted_eigenvalues(hessian: Matrix3<Real>) -> [Real; 3] {
    let eig = SymmetricEigen::new(hessian);
    let mut values = [eig.eigenvalues[0], eig.eigenvalues[1], eig.eigenvalues[2]];
    values.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    values
}

fn classify_critical_point(eigenvalues: [Real; 3]) -> CriticalPointKind {
    let mut positive = 0usize;
    let mut negative = 0usize;
    for value in eigenvalues {
        if value > 1.0e-10 {
            positive += 1;
        } else if value < -1.0e-10 {
            negative += 1;
        }
    }
    match (negative, positive) {
        (3, 0) => CriticalPointKind::Nuclear,
        (2, 1) => CriticalPointKind::Bond,
        (1, 2) => CriticalPointKind::Ring,
        (0, 3) => CriticalPointKind::Cage,
        _ => CriticalPointKind::Degenerate,
    }
}
