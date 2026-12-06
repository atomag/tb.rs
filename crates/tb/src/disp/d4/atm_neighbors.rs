//! Exact image neighbors for the ATM energy and derivative owners.
//!
//! Rows retain atom order and images retain lattice order. This preserves the
//! existing triple reduction order, including repeated atoms in periodic cells.

use mctc::{env::Real, io::Structure};
use ndarray::Array2;

#[derive(Clone, Copy, Debug)]
pub(super) struct Image {
    pub translation: usize,
    pub vector: [Real; 3],
    pub squared: Real,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
    pub atom: usize,
    pub start: usize,
    pub end: usize,
}

#[derive(Default)]
pub(super) struct AtmNeighbors {
    pub rows: Vec<Row>,
    pub images: Vec<Image>,
}

#[cfg(test)]
thread_local! {
    // Dense enumeration is a test oracle for the pruning transformation.
    pub(super) static DENSE_REFERENCE: std::cell::Cell<bool> = const {
        std::cell::Cell::new(false)
    };
}

impl AtmNeighbors {
    pub fn with_capacity(atoms: usize) -> Self {
        Self { rows: Vec::with_capacity(atoms), images: Vec::with_capacity(atoms) }
    }

    pub fn update(
        &mut self,
        structure: &Structure,
        trans: &Array2<Real>,
        center: usize,
        cutoff2: Real,
    ) {
        self.rows.clear();
        self.images.clear();
        let origin = structure.positions[center];
        #[cfg(test)]
        let dense = DENSE_REFERENCE.with(std::cell::Cell::get);
        #[cfg(not(test))]
        let dense = false;
        for atom in 0..=center {
            let position = structure.positions[atom];
            let start = self.images.len();
            for translation in 0..trans.ncols() {
                let vector = [
                    position.x + trans[[0, translation]] - origin.x,
                    position.y + trans[[1, translation]] - origin.y,
                    position.z + trans[[2, translation]] - origin.z,
                ];
                let squared = super::dot3(vector, vector);
                if dense || !(squared > cutoff2 || squared < Real::EPSILON) {
                    self.images.push(Image { translation, vector, squared });
                }
            }
            if self.images.len() != start {
                self.rows.push(Row { atom, start, end: self.images.len() });
            }
        }
    }

    #[inline]
    pub fn row(&self, row: &Row) -> &[Image] {
        &self.images[row.start..row.end]
    }
}
