//! Lebedev quadrature grid for spherical integration.
//!
//! Delegates all octahedral Lebedev-Laikov quadrature rules (orders 3..=131,
//! 6..=5810 points) to the shared `solvation::lebedev` crate while preserving
//! `tb`'s `ndarray` `LebedevGrid` interface (weights summed to `4π`).

use mctc::env::Real;
use ndarray::{Array1, Array2};

/// Available Lebedev-Laikov grid sizes (number of points for each grid order).
pub const GRID_SIZE: [usize; 32] = solvation::lebedev::GRID_SIZE;

/// Get grid size for a given grid order (1-based index).
pub fn grid_size(order: usize) -> usize {
    solvation::lebedev::grid_size(order)
}

/// Find the largest grid order that has `<= n_points` (1-based index).
pub fn list_bisection(n_points: usize) -> usize {
    solvation::lebedev::list_bisection(n_points)
}

/// Lebedev grid for spherical integration.
#[derive(Debug, Clone)]
pub struct LebedevGrid {
    /// Number of grid points.
    pub npoints: usize,
    /// Grid points on unit sphere (`npoints x 3`).
    pub points: Array2<Real>,
    /// Quadrature weights (`npoints`, summing to `4π`).
    pub weights: Array1<Real>,
}

/// Lebedev grid order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LebedevOrder {
    Order3 = 3,
    Order5 = 5,
    Order7 = 7,
    Order9 = 9,
    Order11 = 11,
    Order13 = 13,
    Order15 = 15,
    Order17 = 17,
    Order19 = 19,
    Order21 = 21,
    Order23 = 23,
    Order25 = 25,
    Order27 = 27,
    Order29 = 29,
    Order31 = 31,
    Order35 = 35,
    Order41 = 41,
    Order47 = 47,
    Order53 = 53,
    Order59 = 59,
    Order65 = 65,
    Order71 = 71,
    Order77 = 77,
    Order83 = 83,
    Order89 = 89,
    Order95 = 95,
    Order101 = 101,
    Order107 = 107,
    Order113 = 113,
    Order119 = 119,
    Order125 = 125,
    Order131 = 131,
}

impl LebedevOrder {
    const ALL: [Self; 32] = [
        Self::Order3,
        Self::Order5,
        Self::Order7,
        Self::Order9,
        Self::Order11,
        Self::Order13,
        Self::Order15,
        Self::Order17,
        Self::Order19,
        Self::Order21,
        Self::Order23,
        Self::Order25,
        Self::Order27,
        Self::Order29,
        Self::Order31,
        Self::Order35,
        Self::Order41,
        Self::Order47,
        Self::Order53,
        Self::Order59,
        Self::Order65,
        Self::Order71,
        Self::Order77,
        Self::Order83,
        Self::Order89,
        Self::Order95,
        Self::Order101,
        Self::Order107,
        Self::Order113,
        Self::Order119,
        Self::Order125,
        Self::Order131,
    ];

    fn to_leaf(self) -> solvation::lebedev::LebedevOrder {
        solvation::lebedev::LebedevOrder::from_points(self.npoints())
            .expect("matching leaf LebedevOrder")
    }

    /// Get number of points for this order.
    pub fn npoints(self) -> usize {
        let idx = Self::ALL
            .iter()
            .position(|&o| o == self)
            .expect("valid LebedevOrder");
        GRID_SIZE[idx]
    }

    /// Get maximum angular momentum this grid can integrate exactly.
    pub fn max_angular_momentum(self) -> usize {
        self as usize
    }

    /// Convert a 1-based tblite/Fortran Lebedev grid index into the Rust selector.
    pub fn from_grid_index(index: usize) -> Result<Self, String> {
        if (1..=Self::ALL.len()).contains(&index) {
            Ok(Self::ALL[index - 1])
        } else {
            Err(format!(
                "Lebedev grid index {index} is not translated; supported grid indices are 1..=32"
            ))
        }
    }
}

/// Grid point with Cartesian coordinates.
#[derive(Debug, Clone, Copy)]
pub struct GridPoint {
    pub x: Real,
    pub y: Real,
    pub z: Real,
}

impl GridPoint {
    pub fn from_array(arr: &[Real]) -> Self {
        Self {
            x: arr[0],
            y: arr[1],
            z: arr[2],
        }
    }
}

impl LebedevGrid {
    /// Create Lebedev grid of specified order.
    pub fn new(order: LebedevOrder) -> Self {
        let leaf = solvation::lebedev::LebedevGrid::new(order.to_leaf());
        let npoints = leaf.len();
        let mut flat = Vec::with_capacity(npoints * 3);
        for p in &leaf.points {
            flat.extend_from_slice(p);
        }
        Self {
            npoints,
            points: Array2::from_shape_vec((npoints, 3), flat).unwrap(),
            weights: Array1::from_vec(leaf.solid_angle_weights()),
        }
    }

    /// Create Lebedev grid appropriate for given angular momentum.
    pub fn for_angular_momentum(l: usize) -> Self {
        let order = LebedevOrder::ALL
            .iter()
            .copied()
            .find(|o| o.max_angular_momentum() >= l)
            .unwrap_or_else(|| {
                panic!(
                    "Lebedev angular momentum {l} is not translated; explicit support currently stops at Order131"
                )
            });
        Self::new(order)
    }

    /// Integrate a function over the sphere using this grid.
    pub fn integrate<F>(&self, mut f: F) -> Real
    where
        F: FnMut(Real, Real, Real) -> Real,
    {
        let mut result = 0.0;
        for i in 0..self.npoints {
            let x = self.points[[i, 0]];
            let y = self.points[[i, 1]];
            let z = self.points[[i, 2]];
            result += f(x, y, z) * self.weights[i];
        }
        result
    }

    /// Get a single grid point and weight.
    pub fn get_point(&self, idx: usize) -> ([Real; 3], Real) {
        (
            [
                self.points[[idx, 0]],
                self.points[[idx, 1]],
                self.points[[idx, 2]],
            ],
            self.weights[idx],
        )
    }
}

/// Generate sphere surface points with Lebedev grid.
pub fn generate_sphere_surface(
    center: &[Real; 3],
    radius: Real,
    order: LebedevOrder,
) -> (Array2<Real>, Array1<Real>) {
    let grid = LebedevGrid::new(order);
    let npoints = grid.npoints;

    let mut positions = Array2::zeros((npoints, 3));
    let mut weights = Array1::zeros(npoints);

    for i in 0..npoints {
        positions[[i, 0]] = center[0] + radius * grid.points[[i, 0]];
        positions[[i, 1]] = center[1] + radius * grid.points[[i, 1]];
        positions[[i, 2]] = center[2] + radius * grid.points[[i, 2]];
        weights[i] = grid.weights[i] * radius * radius;
    }

    (positions, weights)
}

/// Get default Lebedev grid (order 5, 14 points).
pub fn default_grid() -> LebedevGrid {
    LebedevGrid::new(LebedevOrder::Order5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lebedev_grid_z2_integration() {
        let grid = LebedevGrid::new(LebedevOrder::Order5);
        let mut integral = 0.0;
        for i in 0..grid.npoints {
            let z = grid.points[[i, 2]];
            integral += grid.weights[i] * z * z;
        }
        let expected = 4.0 * std::f64::consts::PI / 3.0;
        assert!((integral - expected).abs() < 1e-10);
    }

    #[test]
    fn test_generate_sphere_surface() {
        let center = [0.0, 0.0, 0.0];
        let radius = 2.0;
        let (positions, weights) = generate_sphere_surface(&center, radius, LebedevOrder::Order5);
        assert_eq!(positions.nrows(), 14);
        assert_eq!(weights.len(), 14);
        for i in 0..14 {
            let dx = positions[[i, 0]] - center[0];
            let dy = positions[[i, 1]] - center[1];
            let dz = positions[[i, 2]] - center[2];
            let r = (dx * dx + dy * dy + dz * dz).sqrt();
            assert!((r - radius).abs() < 1e-10);
        }
    }

    #[test]
    fn test_grid_point_and_default_grid() {
        let point = GridPoint::from_array(&[1.0, 2.0, 3.0]);
        assert_eq!((point.x, point.y, point.z), (1.0, 2.0, 3.0));
        assert_eq!(default_grid().npoints, 14);
        assert_eq!(
            LebedevOrder::from_grid_index(9).unwrap(),
            LebedevOrder::Order19
        );
        assert_eq!(
            LebedevOrder::from_grid_index(32).unwrap(),
            LebedevOrder::Order131
        );
        assert_eq!(
            LebedevGrid::for_angular_momentum(77).npoints,
            LebedevOrder::Order77.npoints()
        );
        assert_eq!(
            LebedevGrid::for_angular_momentum(131).npoints,
            LebedevOrder::Order131.npoints()
        );
    }

    #[test]
    fn test_all_grids_constant_and_unit_sphere() {
        let expected = 4.0 * std::f64::consts::PI;
        for &order in &LebedevOrder::ALL {
            let grid = LebedevGrid::new(order);
            assert_eq!(grid.npoints, order.npoints());
            assert!((grid.weights.sum() - expected).abs() < 1e-10);
            for i in 0..grid.npoints {
                let r = grid.points[[i, 0]].powi(2)
                    + grid.points[[i, 1]].powi(2)
                    + grid.points[[i, 2]].powi(2);
                assert!((r - 1.0).abs() < 1e-10);
            }
        }
    }
}
