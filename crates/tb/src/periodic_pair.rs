//! Canonical atom/image-pair traversal for periodic real-space kernels.
//!
//! A single traversal description is shared by forward matrix/energy assembly,
//! Cartesian derivatives, and environment-descriptor adjoints.  Keeping the
//! integer lattice image and multiplicity on every item prevents forward and
//! derivative paths from silently disagreeing about translated self images.

use crate::adjlist::{AdjacencyList, SpatialCellList};
use mctc::env::{Error, Real, Result};
use mctc::io::{PeriodicBoundary, Structure};
use mctc::lattice::{get_translations, lattice_array, periodic_flags};

/// One lower-triangular atom/image pair.
///
/// `multiplicity` is two for distinct atom pairs because the reverse AO block
/// is represented by symmetry, and one for same-atom image pairs.  The central
/// same-atom item is retained explicitly and marked so each consumer can route
/// it to its onsite implementation without reconstructing pair semantics.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodicPair {
    pub iat: usize,
    pub jat: usize,
    /// Index in the origin-first lattice-image list used to construct this pair.
    pub translation_index: usize,
    pub image: [i32; 3],
    pub multiplicity: Real,
}

/// Canonical lower-triangular atom/image traversal grouped by `iat`.
#[derive(Debug, Clone, PartialEq)]
pub struct PeriodicPairList {
    pairs: Vec<PeriodicPair>,
    offsets: Vec<usize>,
}

impl PeriodicPair {
    #[inline]
    pub fn is_central_self(&self) -> bool {
        self.iat == self.jat && self.translation_index == 0 && self.image == [0, 0, 0]
    }

    /// Whether both partners are the same atom (any image), i.e. an onsite or
    /// translated-self block.  Equivalent to `multiplicity == 1.0` without
    /// reading a same-atom decision back out of the numeric weight.
    #[inline]
    pub fn is_same_atom(&self) -> bool {
        self.iat == self.jat
    }

    /// Cartesian lattice translation represented by this integer image.
    #[inline]
    pub fn cartesian_translation(&self, structure: &Structure) -> [Real; 3] {
        let Some(lattice) = structure.lattice.as_ref() else {
            return [0.0; 3];
        };
        let image = self.image;
        [
            image[0] as Real * lattice.vectors[(0, 0)]
                + image[1] as Real * lattice.vectors[(0, 1)]
                + image[2] as Real * lattice.vectors[(0, 2)],
            image[0] as Real * lattice.vectors[(1, 0)]
                + image[1] as Real * lattice.vectors[(1, 1)]
                + image[2] as Real * lattice.vectors[(1, 2)],
            image[0] as Real * lattice.vectors[(2, 0)]
                + image[1] as Real * lattice.vectors[(2, 1)]
                + image[2] as Real * lattice.vectors[(2, 2)],
        ]
    }

    /// Displacement `R_i - R_j - L(image)`.
    #[inline]
    pub fn displacement(&self, structure: &Structure) -> [Real; 3] {
        let translation = self.cartesian_translation(structure);
        let pos_i = structure.positions[self.iat];
        let pos_j = structure.positions[self.jat];
        [
            pos_i.x - pos_j.x - translation[0],
            pos_i.y - pos_j.y - translation[1],
            pos_i.z - pos_j.z - translation[2],
        ]
    }
}

impl PeriodicPairList {
    /// Build the canonical lower-triangular atom/image list.
    ///
    /// The repetition box is identical to the standard cutoff helper.  The
    /// central self item is always retained; noncentral items are retained only
    /// when their actual pair distance lies within `cutoff`.
    pub fn new(structure: &Structure, cutoff: Real) -> Result<Self> {
        if !cutoff.is_finite() || cutoff <= 0.0 {
            return Err(Error::InvalidInput(format!(
                "periodic-pair cutoff must be positive and finite, got {cutoff}"
            )));
        }

        let images = lattice_images_for_structure_cutoff(structure, cutoff)?;
        let cutoff2 = cutoff * cutoff;
        let self_tol = AdjacencyList::epsilon_at(cutoff2);
        let natoms = structure.natoms;
        let ntr = images.len();
        let mut pairs = Vec::new();
        let mut offsets = Vec::with_capacity(natoms + 1);

        if natoms.saturating_mul(ntr) >= 128 {
            let cart_trans: Vec<[Real; 3]> = images
                .iter()
                .map(|&image| {
                    let Some(lattice) = structure.lattice.as_ref() else {
                        return [0.0; 3];
                    };
                    [
                        image[0] as Real * lattice.vectors[(0, 0)]
                            + image[1] as Real * lattice.vectors[(0, 1)]
                            + image[2] as Real * lattice.vectors[(0, 2)],
                        image[0] as Real * lattice.vectors[(1, 0)]
                            + image[1] as Real * lattice.vectors[(1, 1)]
                            + image[2] as Real * lattice.vectors[(1, 2)],
                        image[0] as Real * lattice.vectors[(2, 0)]
                            + image[1] as Real * lattice.vectors[(2, 1)]
                            + image[2] as Real * lattice.vectors[(2, 2)],
                    ]
                })
                .collect();
            let mut image_positions = Vec::with_capacity(natoms * ntr);
            for jat in 0..natoms {
                let pj = structure.positions[jat];
                for t in &cart_trans {
                    image_positions.push([pj.x + t[0], pj.y + t[1], pj.z + t[2]]);
                }
            }
            if let Some(grid) = SpatialCellList::try_new(&image_positions, cutoff) {
                let mut atom_pairs = Vec::<PeriodicPair>::new();
                for iat in 0..natoms {
                    offsets.push(pairs.len());
                    atom_pairs.clear();
                    let pi = structure.positions[iat];
                    // Always include central self pair (iat, iat, 0, [0, 0, 0]).
                    if let Some(&origin_image) = images.first() {
                        if origin_image == [0, 0, 0] {
                            atom_pairs.push(PeriodicPair {
                                iat,
                                jat: iat,
                                translation_index: 0,
                                image: origin_image,
                                multiplicity: 1.0,
                            });
                        }
                    }
                    grid.for_each_candidate([pi.x, pi.y, pi.z], |item_idx| {
                        let jat = item_idx / ntr;
                        if jat > iat {
                            return;
                        }
                        let translation_index = item_idx % ntr;
                        let image = images[translation_index];
                        if iat == jat && image == [0, 0, 0] {
                            return;
                        }
                        let pair = PeriodicPair {
                            iat,
                            jat,
                            translation_index,
                            image,
                            multiplicity: if iat == jat { 1.0 } else { 2.0 },
                        };
                        let dr = pair.displacement(structure);
                        let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                        if r2 >= self_tol && r2 <= cutoff2 {
                            atom_pairs.push(pair);
                        }
                    });
                    atom_pairs
                        .sort_unstable_by_key(|p| (p.jat, p.translation_index));
                    pairs.extend_from_slice(&atom_pairs);
                }
                offsets.push(pairs.len());
                return Ok(Self { pairs, offsets });
            }
        }

        for iat in 0..natoms {
            offsets.push(pairs.len());
            for jat in 0..=iat {
                for (translation_index, &image) in images.iter().enumerate() {
                    let is_central_self = iat == jat && image == [0, 0, 0];
                    let multiplicity = if iat == jat { 1.0 } else { 2.0 };
                    let pair = PeriodicPair {
                        iat,
                        jat,
                        translation_index,
                        image,
                        multiplicity,
                    };
                    if is_central_self {
                        pairs.push(pair);
                        continue;
                    }

                    let dr = pair.displacement(structure);
                    let r2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
                    if r2 < self_tol || r2 > cutoff2 {
                        continue;
                    }
                    pairs.push(pair);
                }
            }
        }
        offsets.push(pairs.len());

        Ok(Self { pairs, offsets })
    }

    #[inline]
    pub fn pairs(&self) -> &[PeriodicPair] {
        &self.pairs
    }

    #[inline]
    pub fn pairs_for_atom(&self, iat: usize) -> &[PeriodicPair] {
        &self.pairs[self.offsets[iat]..self.offsets[iat + 1]]
    }
}

/// Integer lattice images in the same origin-first sign ordering as
/// `get_lattice_points_rep_3d`.
pub fn lattice_images_for_structure_cutoff(
    structure: &Structure,
    cutoff: Real,
) -> Result<Vec<[i32; 3]>> {
    if !cutoff.is_finite() || cutoff <= 0.0 {
        return Err(Error::InvalidInput(format!(
            "lattice-image cutoff must be positive and finite, got {cutoff}"
        )));
    }
    let Some(lattice) = structure.lattice.as_ref() else {
        return Ok(vec![[0, 0, 0]]);
    };
    if structure.periodic == PeriodicBoundary::None {
        return Ok(vec![[0, 0, 0]]);
    }

    let flags = periodic_flags(structure.periodic);
    let lat = lattice_array(lattice);
    let mut rep = get_translations(lat.view(), cutoff);
    for axis in 0..3 {
        if !flags[axis] {
            rep[axis] = 0;
        }
    }

    let mut images =
        Vec::with_capacity(((2 * rep[0] + 1) * (2 * rep[1] + 1) * (2 * rep[2] + 1)) as usize);
    for ix in 0..=rep[0] {
        for iy in 0..=rep[1] {
            for iz in 0..=rep[2] {
                let sx: &[i32] = if ix > 0 { &[1, -1] } else { &[1] };
                let sy: &[i32] = if iy > 0 { &[1, -1] } else { &[1] };
                let sz: &[i32] = if iz > 0 { &[1, -1] } else { &[1] };
                for &jx in sx {
                    for &jy in sy {
                        for &jz in sz {
                            images.push([
                                i32::try_from(ix).map_err(|_| {
                                    Error::InvalidInput("lattice image exceeds i32".into())
                                })? * jx,
                                i32::try_from(iy).map_err(|_| {
                                    Error::InvalidInput("lattice image exceeds i32".into())
                                })? * jy,
                                i32::try_from(iz).map_err(|_| {
                                    Error::InvalidInput("lattice image exceeds i32".into())
                                })? * jz,
                            ]);
                        }
                    }
                }
            }
        }
    }
    Ok(images)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::{Matrix3, Point3};

    #[test]
    fn one_atom_cubic_pair_list_keeps_central_and_translated_self_images() {
        let lattice = Lattice::new(Matrix3::identity());
        let structure = Structure::new(vec![Element::Hydrogen], vec![Point3::origin()])
            .expect("one atom")
            .with_lattice(lattice, PeriodicBoundary::Bulk);
        let pairs = PeriodicPairList::new(&structure, 1.01).expect("pairs");

        assert_eq!(pairs.pairs_for_atom(0).len(), 7);
        assert_eq!(
            pairs
                .pairs()
                .iter()
                .filter(|pair| pair.is_central_self())
                .count(),
            1
        );
        assert!(pairs
            .pairs()
            .iter()
            .all(|pair| (pair.multiplicity - 1.0).abs() < Real::EPSILON));
        for image in [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ] {
            assert!(pairs.pairs().iter().any(|pair| pair.image == image));
        }
    }

    #[test]
    fn distinct_pair_has_twofold_multiplicity_and_central_self_is_explicit() {
        let structure = Structure::new(
            vec![Element::Hydrogen, Element::Hydrogen],
            vec![Point3::origin(), Point3::new(0.7, 0.0, 0.0)],
        )
        .expect("dimer");
        let pairs = PeriodicPairList::new(&structure, 2.0).expect("pairs");

        assert_eq!(pairs.pairs().len(), 3);
        let distinct = pairs
            .pairs()
            .iter()
            .find(|pair| pair.iat == 1 && pair.jat == 0)
            .expect("distinct pair");
        assert_eq!(distinct.image, [0, 0, 0]);
        assert_eq!(distinct.translation_index, 0);
        assert_eq!(distinct.multiplicity, 2.0);
        assert!(!distinct.is_central_self());
        assert_eq!(
            pairs
                .pairs()
                .iter()
                .filter(|pair| pair.is_central_self())
                .count(),
            2
        );
    }

    #[test]
    fn cell_list_periodic_pair_list_matches_reference_order() {
        let mut elements = Vec::with_capacity(180);
        let mut positions = Vec::with_capacity(180);
        for ix in 0..6 {
            for iy in 0..6 {
                for iz in 0..5 {
                    elements.push(Element::Hydrogen);
                    positions.push(Point3::new(
                        ix as Real * 2.0,
                        iy as Real * 2.0,
                        iz as Real * 2.0,
                    ));
                }
            }
        }
        let structure = Structure::new(elements, positions).expect("180 atoms");
        let cutoff = 2.5;
        let list = PeriodicPairList::new(&structure, cutoff).expect("periodic pairs");
        let cutoff2 = cutoff * cutoff;
        let self_tol = AdjacencyList::epsilon_at(cutoff2);
        for iat in 0..structure.natoms {
            let mut expected = Vec::new();
            for jat in 0..=iat {
                if iat == jat {
                    expected.push(PeriodicPair {
                        iat,
                        jat,
                        translation_index: 0,
                        image: [0, 0, 0],
                        multiplicity: 1.0,
                    });
                } else {
                    let pi = structure.positions[iat];
                    let pj = structure.positions[jat];
                    let dx = pi.x - pj.x;
                    let dy = pi.y - pj.y;
                    let dz = pi.z - pj.z;
                    let r2 = dx * dx + dy * dy + dz * dz;
                    if r2 >= self_tol && r2 <= cutoff2 {
                        expected.push(PeriodicPair {
                            iat,
                            jat,
                            translation_index: 0,
                            image: [0, 0, 0],
                            multiplicity: 2.0,
                        });
                    }
                }
            }
            assert_eq!(list.pairs_for_atom(iat), expected.as_slice());
        }
    }
}

