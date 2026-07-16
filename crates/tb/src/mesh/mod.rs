//! Meshing utilities for periodic systems
//!
//! Provides meshing utilities for periodic systems.

use ndarray::prelude::*;

/// Mesh grid point
#[derive(Debug, Clone, Copy)]
pub struct GridPoint {
    /// Grid coordinates
    pub coordinates: [f64; 3],
    /// Index
    pub index: usize,
}

impl GridPoint {
    /// Create a new grid point
    pub fn new(x: f64, y: f64, z: f64, index: usize) -> Self {
        Self {
            coordinates: [x, y, z],
            index,
        }
    }

    /// Distance to another grid point
    pub fn distance(&self, other: &GridPoint) -> f64 {
        let dx = self.coordinates[0] - other.coordinates[0];
        let dy = self.coordinates[1] - other.coordinates[1];
        let dz = self.coordinates[2] - other.coordinates[2];
        (dx * dx + dy * dy + dz * dz).sqrt()
    }
}

/// Meshing parameters
#[derive(Debug, Clone)]
pub struct MeshParameters {
    /// Grid resolution
    pub resolution: f64,
    /// Padding around system
    pub padding: f64,
}

impl MeshParameters {
    /// Create new meshing parameters
    pub fn new(resolution: f64, padding: f64) -> Self {
        Self {
            resolution,
            padding,
        }
    }
}

impl Default for MeshParameters {
    fn default() -> Self {
        Self::new(0.1, 2.0)
    }
}

/// Periodic mesh generator
#[derive(Debug, Clone)]
pub struct PeriodicMesh {
    /// Lattice vectors
    pub lattice: Array2<f64>,
    /// Reciprocal lattice vectors
    pub reciprocal: Array2<f64>,
    /// Grid dimensions
    pub grid_dims: [usize; 3],
    /// Grid points
    pub points: Vec<GridPoint>,
}

impl PeriodicMesh {
    /// Create a new periodic mesh from lattice vectors and parameters
    pub fn new(lattice: &ArrayView2<f64>, params: &MeshParameters) -> Self {
        let reciprocal = Self::calculate_reciprocal(lattice);
        let grid_dims = Self::calculate_grid_dims(lattice, params);
        let points = Self::generate_grid_points(lattice, grid_dims);

        Self {
            lattice: lattice.to_owned(),
            reciprocal,
            grid_dims,
            points,
        }
    }

    /// Calculate reciprocal lattice vectors
    fn calculate_reciprocal(lattice: &ArrayView2<f64>) -> Array2<f64> {
        let a = lattice.slice(s![0, ..]).to_owned();
        let b = lattice.slice(s![1, ..]).to_owned();
        let c = lattice.slice(s![2, ..]).to_owned();

        let volume = a[0usize] * (b[1usize] * c[2usize] - b[2usize] * c[1usize])
            + a[1usize] * (b[2usize] * c[0usize] - b[0usize] * c[2usize])
            + a[2usize] * (b[0usize] * c[1usize] - b[1usize] * c[0usize]);

        let bxc = array![
            b[1usize] * c[2usize] - b[2usize] * c[1usize],
            b[2usize] * c[0usize] - b[0usize] * c[2usize],
            b[0usize] * c[1usize] - b[1usize] * c[0usize],
        ];
        let cxa = array![
            c[1usize] * a[2usize] - c[2usize] * a[1usize],
            c[2usize] * a[0usize] - c[0usize] * a[2usize],
            c[0usize] * a[1usize] - c[1usize] * a[0usize],
        ];
        let axb = array![
            a[1usize] * b[2usize] - a[2usize] * b[1usize],
            a[2usize] * b[0usize] - a[0usize] * b[2usize],
            a[0usize] * b[1usize] - a[1usize] * b[0usize],
        ];

        let mut reciprocal = Array2::zeros((3, 3));
        reciprocal
            .slice_mut(s![0, ..])
            .assign(&(2.0 * std::f64::consts::PI / volume * &bxc));
        reciprocal
            .slice_mut(s![1, ..])
            .assign(&(2.0 * std::f64::consts::PI / volume * &cxa));
        reciprocal
            .slice_mut(s![2, ..])
            .assign(&(2.0 * std::f64::consts::PI / volume * &axb));

        reciprocal
    }

    /// Calculate grid dimensions based on lattice and resolution
    fn calculate_grid_dims(lattice: &ArrayView2<f64>, params: &MeshParameters) -> [usize; 3] {
        let mut dims = [0; 3];
        for i in 0..3 {
            let length =
                (lattice[(i, 0)].powi(2) + lattice[(i, 1)].powi(2) + lattice[(i, 2)].powi(2))
                    .sqrt();
            let grid_length = length + 2.0 * params.padding;
            dims[i] = (grid_length / params.resolution).ceil() as usize;
        }
        dims
    }

    /// Generate grid points
    fn generate_grid_points(lattice: &ArrayView2<f64>, grid_dims: [usize; 3]) -> Vec<GridPoint> {
        let mut points = Vec::new();
        let mut index = 0;

        for i in 0..grid_dims[0] {
            for j in 0..grid_dims[1] {
                for k in 0..grid_dims[2] {
                    let x = i as f64 / grid_dims[0] as f64;
                    let y = j as f64 / grid_dims[1] as f64;
                    let z = k as f64 / grid_dims[2] as f64;

                    let coords: ndarray::Array1<f64> = x * lattice.slice(s![0, ..]).to_owned()
                        + y * lattice.slice(s![1, ..]).to_owned()
                        + z * lattice.slice(s![2, ..]).to_owned();

                    points.push(GridPoint::new(
                        coords[0usize],
                        coords[1usize],
                        coords[2usize],
                        index,
                    ));
                    index += 1;
                }
            }
        }

        points
    }

    /// Get number of grid points
    pub fn num_points(&self) -> usize {
        self.points.len()
    }

    /// Get grid point at index
    pub fn point(&self, index: usize) -> Option<&GridPoint> {
        self.points.get(index)
    }

    /// Find nearest grid point to coordinates
    pub fn find_nearest(&self, coordinates: &[f64; 3]) -> Option<&GridPoint> {
        let mut min_dist = f64::INFINITY;
        let mut nearest = None;

        for point in &self.points {
            let dx = point.coordinates[0] - coordinates[0];
            let dy = point.coordinates[1] - coordinates[1];
            let dz = point.coordinates[2] - coordinates[2];
            let dist = dx * dx + dy * dy + dz * dz;

            if dist < min_dist {
                min_dist = dist;
                nearest = Some(point);
            }
        }

        nearest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grid_point() {
        let point = GridPoint::new(1.0, 2.0, 3.0, 0);
        assert_eq!(point.coordinates, [1.0, 2.0, 3.0]);
        assert_eq!(point.index, 0);

        let other = GridPoint::new(4.0, 5.0, 6.0, 1);
        assert!((point.distance(&other) - 5.196152).abs() < 1e-6);
    }

    #[test]
    fn test_periodic_mesh() {
        let lattice = arr2(&[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
        let params = MeshParameters::new(2.0, 0.0);

        let mesh = PeriodicMesh::new(&lattice.view(), &params);

        assert_eq!(mesh.grid_dims[0], 5);
        assert_eq!(mesh.grid_dims[1], 5);
        assert_eq!(mesh.grid_dims[2], 5);
        assert_eq!(mesh.num_points(), 125);

        let point = mesh.point(0).unwrap();
        assert!((point.coordinates[0]).abs() < 1e-12);

        let nearest = mesh.find_nearest(&[5.0, 5.0, 5.0]);
        assert!(nearest.is_some());
    }
}
