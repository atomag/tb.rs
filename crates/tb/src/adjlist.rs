//! Adjacency list for neighbor search
//!
//! Reference: tblite/src/tblite/adjlist.f90
//!
//! Provides adjacency list implementation for neighbor search and building from structure and cutoff.
//! Includes translation tracking for periodic systems.

use mctc::env::Real;
use mctc::io::Structure;
use ndarray::prelude::*;

/// Adjacency list type with translation tracking for periodic systems
///
/// Reference: tblite/src/tblite/adjlist.f90::adjacency_list
#[derive(Debug, Clone)]
pub struct AdjacencyList {
    /// Number of atoms
    natoms: usize,
    /// Neighbors for each atom (flattened index)
    neighbors: Vec<Vec<usize>>,
    /// Distances to neighbors
    distances: Vec<Vec<f64>>,
    /// Translation indices for each neighbor (stored separately for periodic)
    neighbor_tr: Vec<Vec<usize>>,
    /// Offset indices for each atom (inl in Fortran)
    inl: Vec<usize>,
    /// Flattened neighbor indices (nlat in Fortran)
    nlat: Vec<usize>,
    /// Translation indices for each neighbor (nltr in Fortran)
    nltr: Vec<usize>,
    /// Translation vectors (translations in Fortran)
    translations: Vec<[i32; 3]>,
}

const CELL_LIST_MIN_ITEMS: usize = 128;
const CELL_LIST_MAX_CELLS: usize = 262_144;

/// Flat 3D spatial cell list for `O(N)` neighbor queries within `cutoff`.
///
/// Only constructed when `item_count >= CELL_LIST_MIN_ITEMS`, so small systems
/// incur zero setup or allocation overhead.
pub(crate) struct SpatialCellList {
    origin: [Real; 3],
    inv_cell_size: Real,
    dims: [usize; 3],
    cell_offsets: Vec<usize>,
    cell_items: Vec<usize>,
}

impl SpatialCellList {
    pub(crate) fn try_new(positions: &[[Real; 3]], cutoff: Real) -> Option<Self> {
        if positions.len() < CELL_LIST_MIN_ITEMS || !cutoff.is_finite() || cutoff <= 0.0 {
            return None;
        }
        let mut min_xyz = [Real::INFINITY; 3];
        let mut max_xyz = [Real::NEG_INFINITY; 3];
        for pos in positions {
            if !pos[0].is_finite() || !pos[1].is_finite() || !pos[2].is_finite() {
                return None;
            }
            for c in 0..3 {
                min_xyz[c] = min_xyz[c].min(pos[c]);
                max_xyz[c] = max_xyz[c].max(pos[c]);
            }
        }
        let span = [
            (max_xyz[0] - min_xyz[0]).max(0.0),
            (max_xyz[1] - min_xyz[1]).max(0.0),
            (max_xyz[2] - min_xyz[2]).max(0.0),
        ];
        // If the bounding box is tiny relative to cutoff (< 3 cells per axis),
        // all pairs are in neighboring cells anyway; skip cell-list construction.
        let raw_dims = [
            ((span[0] / cutoff).floor() as usize).saturating_add(1),
            ((span[1] / cutoff).floor() as usize).saturating_add(1),
            ((span[2] / cutoff).floor() as usize).saturating_add(1),
        ];
        let total_cells = raw_dims[0]
            .checked_mul(raw_dims[1])
            .and_then(|v| v.checked_mul(raw_dims[2]))?;
        if total_cells < 27 || total_cells > CELL_LIST_MAX_CELLS {
            return None;
        }
        let inv_cell_size = 1.0 / cutoff;
        let dims = raw_dims;
        let mut counts = vec![0usize; total_cells];
        let mut item_cell = Vec::with_capacity(positions.len());
        for pos in positions {
            let cx = (((pos[0] - min_xyz[0]) * inv_cell_size).floor() as isize)
                .clamp(0, dims[0] as isize - 1) as usize;
            let cy = (((pos[1] - min_xyz[1]) * inv_cell_size).floor() as isize)
                .clamp(0, dims[1] as isize - 1) as usize;
            let cz = (((pos[2] - min_xyz[2]) * inv_cell_size).floor() as isize)
                .clamp(0, dims[2] as isize - 1) as usize;
            let cid = (cx * dims[1] + cy) * dims[2] + cz;
            counts[cid] += 1;
            item_cell.push(cid);
        }
        let mut cell_offsets = Vec::with_capacity(total_cells + 1);
        let mut prefix = 0usize;
        cell_offsets.push(0);
        for &count in &counts {
            prefix += count;
            cell_offsets.push(prefix);
        }
        let mut cursor = cell_offsets[..total_cells].to_vec();
        let mut cell_items = vec![0usize; positions.len()];
        for (item_idx, &cid) in item_cell.iter().enumerate() {
            cell_items[cursor[cid]] = item_idx;
            cursor[cid] += 1;
        }
        Some(Self {
            origin: min_xyz,
            inv_cell_size,
            dims,
            cell_offsets,
            cell_items,
        })
    }

    #[inline]
    pub(crate) fn for_each_candidate(&self, query: [Real; 3], mut f: impl FnMut(usize)) {
        let qx = ((query[0] - self.origin[0]) * self.inv_cell_size).floor() as isize;
        let qy = ((query[1] - self.origin[1]) * self.inv_cell_size).floor() as isize;
        let qz = ((query[2] - self.origin[2]) * self.inv_cell_size).floor() as isize;
        let x0 = (qx - 1).max(0);
        let x1 = (qx + 1).min(self.dims[0] as isize - 1);
        let y0 = (qy - 1).max(0);
        let y1 = (qy + 1).min(self.dims[1] as isize - 1);
        let z0 = (qz - 1).max(0);
        let z1 = (qz + 1).min(self.dims[2] as isize - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }
        for cx in x0..=x1 {
            for cy in y0..=y1 {
                for cz in z0..=z1 {
                    let cid =
                        (cx as usize * self.dims[1] + cy as usize) * self.dims[2] + cz as usize;
                    let start = self.cell_offsets[cid];
                    let end = self.cell_offsets[cid + 1];
                    for &item in &self.cell_items[start..end] {
                        f(item);
                    }
                }
            }
        }
    }
}

impl AdjacencyList {
    pub(crate) fn epsilon_at(value: Real) -> Real {
        let x = value.abs();
        if x == 0.0 {
            Real::from_bits(1)
        } else {
            Real::from_bits(x.to_bits() + 1) - x
        }
    }

    /// Create a new empty adjacency list
    pub fn new(natoms: usize) -> Self {
        Self {
            natoms,
            neighbors: vec![Vec::new(); natoms],
            distances: vec![Vec::new(); natoms],
            neighbor_tr: vec![Vec::new(); natoms],
            inl: vec![0; natoms + 1],
            nlat: Vec::new(),
            nltr: Vec::new(),
            translations: Vec::new(),
        }
    }

    /// Build adjacency list from coordinates and cutoff radius (non-periodic)
    pub fn from_coordinates(coordinates: &ArrayView2<f64>, cutoff: f64) -> Self {
        let natoms = coordinates.shape()[0];
        let mut adjlist = Self::new(natoms);

        // Add zero translation for non-periodic
        adjlist.translations = vec![[0, 0, 0]];

        if natoms >= CELL_LIST_MIN_ITEMS {
            let pos_vec: Vec<[Real; 3]> = (0..natoms)
                .map(|i| [coordinates[(i, 0)], coordinates[(i, 1)], coordinates[(i, 2)]])
                .collect();
            if let Some(grid) = SpatialCellList::try_new(&pos_vec, cutoff) {
                let cutoff2 = cutoff * cutoff;
                let mut hits = Vec::<(usize, f64)>::new();
                for i in 0..natoms {
                    let pi = pos_vec[i];
                    hits.clear();
                    grid.for_each_candidate(pi, |j| {
                        if j != i {
                            let dx = pi[0] - pos_vec[j][0];
                            let dy = pi[1] - pos_vec[j][1];
                            let dz = pi[2] - pos_vec[j][2];
                            let r2 = dx * dx + dy * dy + dz * dz;
                            if r2 <= cutoff2 {
                                let distance = r2.sqrt();
                                if distance <= cutoff {
                                    hits.push((j, distance));
                                }
                            }
                        }
                    });
                    hits.sort_unstable_by_key(|&(j, _)| j);
                    for &(j, distance) in &hits {
                        adjlist.neighbors[i].push(j);
                        adjlist.distances[i].push(distance);
                        adjlist.neighbor_tr[i].push(0);
                    }
                }
                adjlist.build_index_arrays_periodic();
                return adjlist;
            }
        }

        for i in 0..natoms {
            for j in (i + 1)..natoms {
                let dx = coordinates[(i, 0)] - coordinates[(j, 0)];
                let dy = coordinates[(i, 1)] - coordinates[(j, 1)];
                let dz = coordinates[(i, 2)] - coordinates[(j, 2)];
                let distance = (dx * dx + dy * dy + dz * dz).sqrt();

                if distance <= cutoff {
                    adjlist.neighbors[i].push(j);
                    adjlist.distances[i].push(distance);
                    adjlist.neighbor_tr[i].push(0);

                    adjlist.neighbors[j].push(i);
                    adjlist.distances[j].push(distance);
                    adjlist.neighbor_tr[j].push(0);
                }
            }
        }

        // Build the index arrays
        adjlist.build_index_arrays_periodic();

        adjlist
    }

    /// Build adjacency list from a structure with optional periodic boundary conditions
    ///
    /// Reference: tblite/src/tblite/adjlist.f90::new_adjacency_list
    pub fn from_structure(structure: &Structure, cutoff: Real) -> Self {
        let natoms = structure.natoms;
        let mut adjlist = Self::new(natoms);

        if let Some(ref lattice) = structure.lattice {
            // Periodic system - use lattice to find neighbors with translations
            adjlist.build_periodic(structure, cutoff, lattice);
        } else {
            // Non-periodic system
            let mut coords = Array2::zeros((natoms, 3));
            for (i, pos) in structure.positions.iter().enumerate() {
                coords[(i, 0)] = pos.x;
                coords[(i, 1)] = pos.y;
                coords[(i, 2)] = pos.z;
            }
            adjlist = Self::from_coordinates(&coords.view(), cutoff);
        }

        adjlist
    }

    /// Build adjacency list from a structure and caller-supplied Cartesian translations.
    ///
    /// This mirrors tblite's `new_adjacency_list(mol, trans, cutoff, complete)` contract:
    /// the caller owns the translation set and the adjacency list only stores neighbor/translation
    /// indices into that exact ordering.
    pub fn from_structure_with_cartesian_translations(
        structure: &Structure,
        trans: &Array2<Real>,
        cutoff: Real,
        complete: bool,
    ) -> Self {
        let natoms = structure.natoms;
        let ntrans = trans.ncols();
        let mut adjlist = Self::new(natoms);
        adjlist.translations = vec![[0, 0, 0]; ntrans];

        let cutoff2 = cutoff * cutoff;
        let self_tol = Self::epsilon_at(cutoff2);

        if let Some(total_candidates) = natoms.checked_mul(ntrans) {
            if total_candidates >= CELL_LIST_MIN_ITEMS && ntrans > 0 {
                let mut shifted_positions = Vec::with_capacity(total_candidates);
                for j in 0..natoms {
                    let pos_j = structure.positions[j];
                    for itr in 0..ntrans {
                        shifted_positions.push([
                            pos_j.x + trans[[0, itr]],
                            pos_j.y + trans[[1, itr]],
                            pos_j.z + trans[[2, itr]],
                        ]);
                    }
                }
                if let Some(grid) = SpatialCellList::try_new(&shifted_positions, cutoff) {
                    let mut hits = Vec::<(usize, usize, f64)>::new();
                    for i in 0..natoms {
                        let upper = if complete { natoms } else { i + 1 };
                        let pos_i = structure.positions[i];
                        let query = [pos_i.x, pos_i.y, pos_i.z];
                        hits.clear();
                        grid.for_each_candidate(query, |cand_idx| {
                            let j = cand_idx / ntrans;
                            if j >= upper {
                                return;
                            }
                            let itr = cand_idx % ntrans;
                            let dx = pos_i.x - structure.positions[j].x - trans[[0, itr]];
                            let dy = pos_i.y - structure.positions[j].y - trans[[1, itr]];
                            let dz = pos_i.z - structure.positions[j].z - trans[[2, itr]];
                            let r2 = dx * dx + dy * dy + dz * dz;
                            if r2 >= self_tol && r2 <= cutoff2 {
                                hits.push((j, itr, r2.sqrt()));
                            }
                        });
                        hits.sort_unstable_by_key(|&(j, itr, _)| (j, itr));
                        for &(j, itr, dist) in &hits {
                            adjlist.neighbors[i].push(j);
                            adjlist.distances[i].push(dist);
                            adjlist.neighbor_tr[i].push(itr);
                        }
                    }
                    adjlist.build_index_arrays_periodic();
                    return adjlist;
                }
            }
        }

        for i in 0..natoms {
            let upper = if complete { natoms } else { i + 1 };
            let pos_i = structure.positions[i];

            for j in 0..upper {
                let pos_j = structure.positions[j];

                for itr in 0..ntrans {
                    let dx = pos_i.x - pos_j.x - trans[[0, itr]];
                    let dy = pos_i.y - pos_j.y - trans[[1, itr]];
                    let dz = pos_i.z - pos_j.z - trans[[2, itr]];
                    let r2 = dx * dx + dy * dy + dz * dz;

                    if r2 < self_tol || r2 > cutoff2 {
                        continue;
                    }

                    adjlist.neighbors[i].push(j);
                    adjlist.distances[i].push(r2.sqrt());
                    adjlist.neighbor_tr[i].push(itr);
                }
            }
        }

        adjlist.build_index_arrays_periodic();
        adjlist
    }

    /// Build adjacency list for periodic systems
    fn build_periodic(&mut self, structure: &Structure, cutoff: Real, lattice: &mctc::io::Lattice) {
        let natoms = structure.natoms;

        // First, generate lattice points within the cutoff
        let points = Self::generate_lattice_points(lattice, cutoff);
        self.translations = points.clone();
        let ntrans = points.len();

        if let Some(total_candidates) = natoms.checked_mul(ntrans) {
            if total_candidates >= CELL_LIST_MIN_ITEMS && ntrans > 0 {
                let mut shifted_positions = Vec::with_capacity(total_candidates);
                for j in 0..natoms {
                    let pos_j = structure.positions[j];
                    for &tr in &points {
                        let pos_j_tr = pos_j
                            + lattice.vectors.column(0) * tr[0] as Real
                            + lattice.vectors.column(1) * tr[1] as Real
                            + lattice.vectors.column(2) * tr[2] as Real;
                        shifted_positions.push([pos_j_tr.x, pos_j_tr.y, pos_j_tr.z]);
                    }
                }
                if let Some(grid) = SpatialCellList::try_new(&shifted_positions, cutoff) {
                    let cutoff2 = cutoff * cutoff;
                    let mut hits = Vec::<(usize, usize, f64)>::new();
                    for i in 0..natoms {
                        let pos_i = structure.positions[i];
                        let query = [pos_i.x, pos_i.y, pos_i.z];
                        hits.clear();
                        grid.for_each_candidate(query, |cand_idx| {
                            let j = cand_idx / ntrans;
                            let tr_idx = cand_idx % ntrans;
                            let tr = points[tr_idx];
                            if i == j && tr[0] == 0 && tr[1] == 0 && tr[2] == 0 {
                                return;
                            }
                            let p_j_tr = shifted_positions[cand_idx];
                            let dx = pos_i.x - p_j_tr[0];
                            let dy = pos_i.y - p_j_tr[1];
                            let dz = pos_i.z - p_j_tr[2];
                            let r2 = dx * dx + dy * dy + dz * dz;
                            if r2 <= cutoff2 {
                                let distance = r2.sqrt();
                                if distance <= cutoff {
                                    hits.push((j, tr_idx, distance));
                                }
                            }
                        });
                        hits.sort_unstable_by_key(|&(j, tr_idx, _)| (j, tr_idx));
                        for &(j, tr_idx, distance) in &hits {
                            self.neighbors[i].push(j);
                            self.distances[i].push(distance);
                            self.neighbor_tr[i].push(tr_idx);
                        }
                    }
                    self.build_index_arrays_periodic();
                    return;
                }
            }
        }

        // Now find all neighbors within cutoff, including periodic images
        for i in 0..natoms {
            let pos_i = structure.positions[i];

            for j in 0..natoms {
                let pos_j = structure.positions[j];

                // Check all lattice translations
                for (tr_idx, &tr) in points.iter().enumerate() {
                    // Apply translation to position j
                    let pos_j_tr = pos_j
                        + lattice.vectors.column(0) * tr[0] as Real
                        + lattice.vectors.column(1) * tr[1] as Real
                        + lattice.vectors.column(2) * tr[2] as Real;

                    let dx = pos_i.x - pos_j_tr.x;
                    let dy = pos_i.y - pos_j_tr.y;
                    let dz = pos_i.z - pos_j_tr.z;
                    let distance = (dx * dx + dy * dy + dz * dz).sqrt();

                    // Skip self-interaction (i == j and no translation)
                    if i == j && tr[0] == 0 && tr[1] == 0 && tr[2] == 0 {
                        continue;
                    }

                    if distance <= cutoff {
                        self.neighbors[i].push(j);
                        self.distances[i].push(distance);
                        self.neighbor_tr[i].push(tr_idx);
                    }
                }
            }
        }

        // Build the index arrays
        self.build_index_arrays_periodic();
    }

    /// Generate lattice points within a given cutoff
    ///
    /// Reference: tblite/src/tblite/cutoff.f90::get_lattice_points
    fn generate_lattice_points(lattice: &mctc::io::Lattice, cutoff: Real) -> Vec<[i32; 3]> {
        let mut points = Vec::new();

        // Get reciprocal lattice to estimate number of points needed
        let vol = lattice.vectors.determinant().abs();
        if vol < 1e-10 {
            // Not a periodic system
            points.push([0, 0, 0]);
            return points;
        }

        // Get lattice vectors
        let a = lattice.vectors.column(0);
        let b = lattice.vectors.column(1);
        let c = lattice.vectors.column(2);

        // Calculate maximum number of images in each direction
        let max_a = (cutoff / a.norm()).ceil() as i32 + 1;
        let max_b = (cutoff / b.norm()).ceil() as i32 + 1;
        let max_c = (cutoff / c.norm()).ceil() as i32 + 1;

        // Generate all points within the cutoff
        for tr_a in -max_a..=max_a {
            for tr_b in -max_b..=max_b {
                for tr_c in -max_c..=max_c {
                    // Calculate distance from origin for this translation
                    let tr_pos = a * tr_a as Real + b * tr_b as Real + c * tr_c as Real;
                    if tr_pos.norm() <= cutoff * 2.0 {
                        points.push([tr_a, tr_b, tr_c]);
                    }
                }
            }
        }

        // Deduplicate and sort
        points.sort();
        points.dedup();

        points
    }

    /// Build index arrays with translation tracking
    fn build_index_arrays_periodic(&mut self) {
        // Clear existing index arrays
        self.nlat.clear();
        self.nltr.clear();

        let mut idx = 0;
        self.inl[0] = 0;

        for i in 0..self.natoms {
            idx += self.neighbors[i].len();
            self.inl[i + 1] = idx;

            // Add to nlat and nltr
            for (j_idx, &j) in self.neighbors[i].iter().enumerate() {
                self.nlat.push(j);
                if j_idx < self.neighbor_tr[i].len() {
                    self.nltr.push(self.neighbor_tr[i][j_idx]);
                } else {
                    self.nltr.push(0);
                }
            }
        }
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

    /// Get offset array (inl)
    pub fn inl(&self) -> &[usize] {
        &self.inl
    }

    /// Get flattened neighbor indices (nlat)
    pub fn nlat(&self) -> &[usize] {
        &self.nlat
    }

    /// Get translation indices (nltr)
    pub fn nltr(&self) -> &[usize] {
        &self.nltr
    }

    /// Get translation vectors
    pub fn translations(&self) -> &[[i32; 3]] {
        &self.translations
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
    use mctc::io::Element;
    use nalgebra::Point3;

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
        let coordinates = arr2(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);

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

    #[test]
    fn test_adjacency_list_index_arrays() {
        let coordinates = arr2(&[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);

        let adjlist = AdjacencyList::from_coordinates(&coordinates.view(), 1.5);

        // Check inl array
        assert_eq!(adjlist.inl().len(), 4); // natoms + 1
        assert_eq!(adjlist.inl()[0], 0);
        assert_eq!(adjlist.inl()[1], 2); // atom 0 has 2 neighbors
        assert_eq!(adjlist.inl()[2], 4); // atom 1 has 2 neighbors
        assert_eq!(adjlist.inl()[3], 6); // atom 2 has 2 neighbors

        // Check nlat array
        assert_eq!(adjlist.nlat().len(), 6);
        // Atom 0's neighbors should be 1 and 2
        assert_eq!(adjlist.nlat()[0], 1);
        assert_eq!(adjlist.nlat()[1], 2);
    }

    #[test]
    fn test_adjacency_list_from_structure_non_periodic() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen, Element::Oxygen],
            vec![
                Point3::new(0.0, 0.0, 0.0),
                Point3::new(1.0, 0.0, 0.0),
                Point3::new(0.0, 1.0, 0.0),
            ],
        )
        .unwrap();

        let adjlist = AdjacencyList::from_structure(&structure, 1.5);

        assert_eq!(adjlist.natoms(), 3);
        assert_eq!(adjlist.num_neighbors(0), 2); // H at 0 is neighbors with both H and O
        assert_eq!(adjlist.num_neighbors(1), 2); // H at 1 is neighbors with H and O (distance sqrt(2) ≈ 1.414 < 1.5)
        assert_eq!(adjlist.num_neighbors(2), 2); // O is neighbors with both H atoms
    }

    #[test]
    fn test_adjacency_list_empty_translations() {
        let adjlist = AdjacencyList::new(3);
        assert_eq!(adjlist.translations().len(), 0);
        assert_eq!(adjlist.nltr().len(), 0);
        assert_eq!(adjlist.inl().len(), 4);
    }

    #[test]
    fn test_adjacency_list_from_cartesian_translations_matches_reduced_map() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::new(0.0, 0.0, 0.0), Point3::new(1.0, 0.0, 0.0)],
        )
        .unwrap();
        let mut trans = Array2::zeros((3, 1));
        trans[[0, 0]] = 0.0;
        trans[[1, 0]] = 0.0;
        trans[[2, 0]] = 0.0;

        let adjlist = AdjacencyList::from_structure_with_cartesian_translations(
            &structure, &trans, 1.5, false,
        );

        assert_eq!(adjlist.num_neighbors(0), 0);
        assert_eq!(adjlist.num_neighbors(1), 1);
        assert_eq!(adjlist.nlat(), &[0]);
        assert_eq!(adjlist.nltr(), &[0]);
    }

    #[test]
    fn test_adjacency_list_cell_list_parity_for_large_system() {
        // 6x6x5 = 180 atoms (>= 128 threshold) spaced by 2.0 Bohr so cutoff 2.5
        // spans > 3 cells along each axis and exercises SpatialCellList.
        let mut coords = Vec::with_capacity(180);
        for ix in 0..6 {
            for iy in 0..6 {
                for iz in 0..5 {
                    coords.push([ix as f64 * 2.0, iy as f64 * 2.0, iz as f64 * 2.0]);
                }
            }
        }
        let natoms = coords.len();
        let arr = Array2::from_shape_fn((natoms, 3), |(i, c)| coords[i][c]);
        let cutoff = 2.5;
        let adj = AdjacencyList::from_coordinates(&arr.view(), cutoff);
        let cutoff2 = cutoff * cutoff;
        for i in 0..natoms {
            let mut expected = Vec::new();
            for j in 0..natoms {
                if i == j {
                    continue;
                }
                let dx = coords[i][0] - coords[j][0];
                let dy = coords[i][1] - coords[j][1];
                let dz = coords[i][2] - coords[j][2];
                let r2 = dx * dx + dy * dy + dz * dz;
                if r2 <= cutoff2 {
                    expected.push(j);
                }
            }
            assert_eq!(adj.neighbors(i).unwrap(), expected.as_slice());
        }
    }
}

