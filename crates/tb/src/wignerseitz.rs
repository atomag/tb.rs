//! Wigner-Seitz cell construction for periodic systems
//!
//! Reference: tblite/src/tblite/wignerseitz.f90
//!
//! Provides construction of Wigner-Seitz cells for finding nearest neighbors
//! in periodic boundary conditions.

use ndarray::{Array2, Array3};

use mctc::env::{Error, Real, Result};
use mctc::io::Structure;

use crate::cutoff::get_lattice_points_cutoff;

/// Small cutoff threshold to create only closest cells
const THR: Real = 1e-8; // sqrt(epsilon(0.0_wp)) in Fortran

/// Tolerance to consider equivalent images
const TOL: Real = 0.01;

/// Information on Wigner-Seitz images
///
/// Reference: tblite/wignerseitz.f90::wignerseitz_cell
#[derive(Debug, Clone)]
pub struct WignerSeitzCell {
    /// Number of images for each atom pair [nat, nat]
    /// Fortran: nimg(mol%nat, mol%nat)
    pub nimg: Array2<usize>,
    /// Translation index for each image [ntr, nat, nat]
    /// Fortran: tridx(ntr, mol%nat, mol%nat)
    pub tridx: Array3<usize>,
    /// Translation vectors [3, n_trans]
    /// Fortran: trans(:, :)
    pub trans: Array2<Real>,
    /// Number of atoms
    pub nat: usize,
    /// Number of translations
    pub ntr: usize,
}

/// Check if a structure is periodic
fn is_structure_periodic(structure: &Structure) -> bool {
    if let Some(ref lattice) = structure.lattice {
        lattice.volume > 0.0
    } else {
        false
    }
}

/// Get lattice vectors from structure as ndarray
fn get_lattice_array(structure: &Structure) -> Option<Array2<Real>> {
    structure.lattice.as_ref().map(|lat| {
        let mut arr = Array2::zeros((3, 3));
        for i in 0..3 {
            for j in 0..3 {
                arr[[i, j]] = lat.vectors[(i, j)];
            }
        }
        arr
    })
}

impl WignerSeitzCell {
    /// Create a new Wigner-Seitz cell from a structure
    ///
    /// Reference: tblite/wignerseitz.f90::new_wignerseitz_cell
    ///
    /// # Arguments
    /// * `structure` - Molecular structure with lattice information
    ///
    /// # Returns
    /// * `WignerSeitzCell` instance
    ///
    /// # Errors
    /// * If lattice information is invalid
    pub fn new(structure: &Structure) -> Result<Self> {
        if !is_structure_periodic(structure) {
            return Ok(Self::new_non_periodic(structure.natoms));
        }

        let lattice = get_lattice_array(structure)
            .ok_or_else(|| Error::InvalidInput("Structure has no lattice".to_string()))?;

        // Generate lattice points within threshold
        // Fortran: call get_lattice_points(mol%periodic, mol%lattice, thr, trans)
        let periodic = [true; 3];
        let trans = get_lattice_points_cutoff(&periodic, lattice.view(), THR)?;
        let ntr = trans.shape()[1];
        let nat = structure.natoms;

        // Allocate arrays - match Fortran exactly
        // Fortran: allocate(self%nimg(mol%nat, mol%nat), self%tridx(ntr, mol%nat, mol%nat))
        let mut nimg = Array2::zeros((nat, nat));
        let mut tridx = Array3::zeros((ntr, nat, nat));

        // Fortran uses 1-indexed loops: do iat = 1, mol%nat; do jat = 1, mol%nat
        // We use 0-indexed, but the logic is the same
        for iat in 0..nat {
            for jat in 0..nat {
                let pos_i = structure.positions[iat];
                let pos_j = structure.positions[jat];

                // Fortran: vec(:) = mol%xyz(:, iat) - mol%xyz(:, jat)
                let vec = [pos_i.x - pos_j.x, pos_i.y - pos_j.y, pos_i.z - pos_j.z];

                let (nimg_ij, tridx_list) = get_pairs(&trans, &vec)?;

                // Fortran: self%nimg(jat, iat) = nimg
                // Note: order is (jat, iat) in Fortran, we use (iat, jat) for Rust ndarray (row-major)
                nimg[[iat, jat]] = nimg_ij;

                // Fortran: self%tridx(:, jat, iat) = tridx
                for (idx, &tr_idx) in tridx_list.iter().enumerate() {
                    tridx[[idx, iat, jat]] = tr_idx;
                }
            }
        }

        Ok(Self {
            nimg,
            tridx,
            trans,
            nat,
            ntr,
        })
    }

    /// Create a minimal Wigner-Seitz cell for non-periodic systems
    fn new_non_periodic(nat: usize) -> Self {
        Self {
            nimg: Array2::ones((nat, nat)),
            tridx: Array3::zeros((1, nat, nat)),
            trans: Array2::zeros((3, 1)),
            nat,
            ntr: 1,
        }
    }

    /// Get the number of images for a given atom pair
    pub fn get_nimg(&self, iat: usize, jat: usize) -> usize {
        self.nimg[[iat, jat]]
    }

    /// Get translation indices for a given atom pair
    pub fn get_tridx(&self, iat: usize, jat: usize) -> Vec<usize> {
        let n = self.nimg[[iat, jat]];
        (0..n).map(|i| self.tridx[[i, iat, jat]]).collect()
    }

    /// Get translation vector by index
    pub fn get_translation(&self, tr_idx: usize) -> Option<[Real; 3]> {
        if tr_idx >= self.ntr {
            return None;
        }
        Some([
            self.trans[[0, tr_idx]],
            self.trans[[1, tr_idx]],
            self.trans[[2, tr_idx]],
        ])
    }

    /// Apply minimum image convention to a vector
    ///
    /// Finds the shortest periodic image of a vector using the Wigner-Seitz cell
    pub fn minimum_image(&self, r_vec: [Real; 3]) -> [Real; 3] {
        let mut min_r = r_vec;
        let mut min_norm_sq = r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2];

        // Check all lattice translations
        for tr_idx in 0..self.ntr {
            let trans = self.get_translation(tr_idx).unwrap();
            let r_trans = [
                r_vec[0] - trans[0],
                r_vec[1] - trans[1],
                r_vec[2] - trans[2],
            ];
            let norm_sq =
                r_trans[0] * r_trans[0] + r_trans[1] * r_trans[1] + r_trans[2] * r_trans[2];

            if norm_sq < min_norm_sq {
                min_norm_sq = norm_sq;
                min_r = r_trans;
            }
        }

        min_r
    }
}

/// Find equivalent image pairs within tolerance
///
/// Reference: tblite/wignerseitz.f90::get_pairs
///
/// Given a displacement vector and lattice translations, find all
/// translation indices that give equivalent minimum distances.
///
/// # Arguments
/// * `trans` - Translation vectors [3, ntr]
/// * `rij` - Displacement vector `[3]`
///
/// # Returns
/// * Tuple of (number of images, list of translation indices)
fn get_pairs(trans: &Array2<Real>, rij: &[Real; 3]) -> Result<(usize, Vec<usize>)> {
    let ntr = trans.shape()[1];
    // Upstream tblite stores the position within the compacted `dist` list in
    // `tridx`, but every consumer indexes the full translation array with it.
    // Once an entry is skipped (the self-image at r2 < THR, i.e. every
    // diagonal iat == jat pair), all subsequent compact positions point one
    // translation too early: the image set gains the excluded origin and loses
    // one member of the symmetric star, which breaks inversion symmetry and
    // produces spurious uniform sublattice forces in perfect crystals. Track
    // the original translation index alongside each surviving distance so
    // `tridx` always refers to the translation that was actually measured.
    let mut dist = Vec::with_capacity(ntr);
    let mut orig = Vec::with_capacity(ntr);

    for itr in 0..ntr {
        let vec = [
            rij[0] - trans[[0, itr]],
            rij[1] - trans[[1, itr]],
            rij[2] - trans[[2, itr]],
        ];
        let r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];

        if r2 < THR {
            continue;
        }

        dist.push(r2);
        orig.push(itr);
    }

    let img = dist.len();
    if img == 0 {
        return Ok((0, Vec::new()));
    }

    let mut mask = vec![true; img];
    let mut pos = 0;
    let mut min_dist = Real::MAX;
    for itr in 0..img {
        if dist[itr] < min_dist {
            min_dist = dist[itr];
            pos = itr;
        }
    }

    let r2_min = dist[pos];
    mask[pos] = false;
    let mut list = Vec::with_capacity(img);
    list.push(orig[pos]);

    loop {
        let mut next_pos = None;
        let mut next_min = Real::MAX;
        for itr in 0..img {
            if mask[itr] && dist[itr] < next_min {
                next_min = dist[itr];
                next_pos = Some(itr);
            }
        }

        let Some(next_pos) = next_pos else {
            break;
        };
        if (dist[next_pos] - r2_min).abs() > TOL {
            break;
        }

        mask[next_pos] = false;
        list.push(orig[next_pos]);
    }

    Ok((list.len(), list))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_wignerseitz_non_periodic() {
        let ws = WignerSeitzCell::new_non_periodic(3);

        assert_eq!(ws.nat, 3);
        assert_eq!(ws.nimg.shape(), &[3, 3]);
        // For non-periodic, each atom pair has exactly 1 image
        for i in 0..3 {
            for j in 0..3 {
                assert_eq!(ws.nimg[[i, j]], 1);
            }
        }
    }

    #[test]
    fn test_get_pairs_basic() {
        // Create simple translation vectors
        let trans =
            Array2::from_shape_vec((3, 3), vec![0.0, 5.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                .unwrap();

        let rij = [2.0, 0.0, 0.0];

        let (nimg, result) = get_pairs(&trans, &rij).unwrap();

        // Should find at least one image
        assert!(nimg >= 1);
        assert_eq!(result.len(), nimg);
    }

    #[test]
    fn diagonal_pairs_select_the_symmetric_nearest_star_without_the_origin() {
        use mctc::io::{Element, Lattice, PeriodicBoundary, Structure};
        use nalgebra::{Matrix3, Point3};

        let a = 10.0;
        let structure = Structure::new(
            vec![Element::from_symbol("Na").unwrap()],
            vec![Point3::new(0.0, 0.0, 0.0)],
        )
        .unwrap()
        .with_lattice(
            Lattice::new(Matrix3::identity() * a),
            PeriodicBoundary::Bulk,
        );

        let ws = WignerSeitzCell::new(&structure).unwrap();
        let nimg = ws.get_nimg(0, 0);
        assert_eq!(nimg, 6, "cubic diagonal pair must keep the full 6-star");

        let mut sum = [0.0_f64; 3];
        for tr in ws.get_tridx(0, 0) {
            let t = ws.get_translation(tr).unwrap();
            let norm = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            assert!(
                (norm - a).abs() < 1.0e-10,
                "diagonal image must be a nearest translation, got |T|={norm}"
            );
            for axis in 0..3 {
                sum[axis] += t[axis];
            }
        }
        // A symmetric star sums to zero; the pre-fix compact indexing instead
        // returned the origin plus an asymmetric subset, whose sum acted as a
        // spurious uniform field on every charged sublattice.
        for (axis, total) in sum.iter().enumerate() {
            assert!(
                total.abs() < 1.0e-10,
                "diagonal image star must be inversion symmetric (axis {axis} sums to {total})"
            );
        }
    }

    #[test]
    fn test_minimum_image() {
        let ws = WignerSeitzCell::new_non_periodic(2);

        // For non-periodic, minimum image should return the vector itself
        let r = [5.0, 0.0, 0.0];
        let min_r = ws.minimum_image(r);

        assert!((min_r[0] - r[0]).abs() < 1e-10);
        assert!((min_r[1] - r[1]).abs() < 1e-10);
        assert!((min_r[2] - r[2]).abs() < 1e-10);
    }
}
