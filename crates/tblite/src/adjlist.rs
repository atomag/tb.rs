//! Adjacency list for neighbor search
//!
//! Provides adjacency list implementation for neighbor search and building from structure and cutoff.

use ndarray::prelude::*;

/// Adjacency list type
#[derive(Debug, Clone)]
pub struct AdjacencyList {
    /// Number of atoms
    natoms: usize,
    /// Neighbors for each atom
    neighbors: Vec<Vec<usize>>,
    /// Distances to neighbors
    distances: Vec<Vec<f64>>,
}

impl AdjacencyList {
    /// Create a new empty adjacency list
    pub fn new(natoms: usize) -> Self {
        Self {
            natoms,
            neighbors: vec![Vec::new(); natoms],
            distances: vec![Vec::new(); natoms],
        }
    }

    /// Build adjacency list from coordinates and cutoff radius
    pub fn from_coordinates(
        coordinates: &ArrayView2<f64>,
        cutoff: f64,
    ) -> Self {
        let natoms = coordinates.shape()[0];
        let mut adjlist = Self::new(natoms);

        for i in 0..natoms {
            for j in (i + 1)..natoms {
                let dx = coordinates[(i, 0)] - coordinates[(j, 0)];
                let dy = coordinates[(i, 1)] - coordinates[(j, 1)];
                let dz = coordinates[(i, 2)] - coordinates[(j, 2)];
                let distance = (dx * dx + dy * dy + dz * dz).sqrt();

                if distance <= cutoff {
                    adjlist.neighbors[i].push(j);
                    adjlist.distances[i].push(distance);

                    adjlist.neighbors[j].push(i);
                    adjlist.distances[j].push(distance);
                }
            }
        }

        adjlist
    }

    /// Get number of atoms
    pub fn natoms(&self) -> usize {
        self.natoms
    }

    /// Get neighbors for a specific atom
    pub fn neighbors(&self, index: usize) -> Option<&[usize]> {
        self.neighbors.get(index).map(|v| v.as_slice())
    }

    /// Get neighbor distances for a specific atom
    pub fn distances(&self, index: usize) -> Option<&[f64]> {
        self.distances.get(index).map(|v| v.as_slice())
    }

    /// Check if two atoms are neighbors
    pub fn are_neighbors(&self, i: usize, j: usize) -> bool {
        if i >= self.natoms || j >= self.natoms {
            return false;
        }

        if i == j {
            return true;
        }

        self.neighbors[i].contains(&j)
    }

    /// Get number of neighbors for an atom
    pub fn num_neighbors(&self, index: usize) -> usize {
        self.neighbors.get(index).map(|v| v.len()).unwrap_or(0)
    }
}

impl Default for AdjacencyList {
    fn default() -> Self {
        Self::new(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_adjacency_list_basic() {
        let adjlist = AdjacencyList::new(3);
        assert_eq!(adjlist.natoms(), 3);
        assert_eq!(adjlist.num_neighbors(0), 0);
        assert_eq!(adjlist.num_neighbors(1), 0);
        assert_eq!(adjlist.num_neighbors(2), 0);
    }

    #[test]
    fn test_adjacency_list_from_coordinates() {
        // Create coordinates for 4 atoms in a square
        let coordinates = arr2(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [2.0, 2.0, 0.0],
        ]);

        let adjlist = AdjacencyList::from_coordinates(&coordinates.view(), 1.5);

        assert_eq!(adjlist.natoms(), 4);

        assert_eq!(adjlist.num_neighbors(0), 2);
        assert!(adjlist.are_neighbors(0, 1));
        assert!(adjlist.are_neighbors(0, 2));
        assert!(!adjlist.are_neighbors(0, 3));

        assert_eq!(adjlist.num_neighbors(1), 2);
        assert!(adjlist.are_neighbors(1, 0));
        assert!(adjlist.are_neighbors(1, 2));
        assert!(!adjlist.are_neighbors(1, 3));

        assert_eq!(adjlist.num_neighbors(2), 2);
        assert!(adjlist.are_neighbors(2, 0));
        assert!(adjlist.are_neighbors(2, 1));
        assert!(!adjlist.are_neighbors(2, 3));

        assert_eq!(adjlist.num_neighbors(3), 0);
    }

    #[test]
    fn test_adjacency_list_distances() {
        let coordinates = arr2(&[
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ]);

        let adjlist = AdjacencyList::from_coordinates(&coordinates.view(), 2.0);

        let distances0 = adjlist.distances(0).unwrap();
        assert_eq!(distances0.len(), 2);
        assert!((distances0[0] - 1.0).abs() < 1e-12);
        assert!((distances0[1] - 1.0).abs() < 1e-12);

        let distances1 = adjlist.distances(1).unwrap();
        assert_eq!(distances1.len(), 2);
        assert!((distances1[0] - 1.0).abs() < 1e-12);
        assert!((distances1[1] - (2.0f64).sqrt()).abs() < 1e-12);
    }
}
