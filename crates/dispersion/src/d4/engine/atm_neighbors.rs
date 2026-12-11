//! Legacy exact image-neighbor helper retained for test-oracle compatibility.
//!
//! Production ATM evaluation now uses the precomputed SoA tables in [`super::atm`].
//! `DENSE_REFERENCE` is kept under `#[cfg(test)]` for existing unit tests.

use mctc::{env::Real, io::Structure};
use ndarray::Array2;

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Image {
    pub translation: usize,
    pub vector: [Real; 3],
    pub squared: Real,
}

#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub(super) struct Row {
    pub atom: usize,
    pub start: usize,
    pub end: usize,
}

#[allow(dead_code)]
#[derive(Default)]
pub(super) struct AtmNeighbors {
    pub rows: Vec<Row>,
    pub images: Vec<Image>,
}

#[cfg(test)]
thread_local! {
    // Dense enumeration toggle retained for legacy test compatibility.
    pub(super) static DENSE_REFERENCE: std::cell::Cell<bool> = const {
        std::cell::Cell::new(false)
    };
}

#[allow(dead_code)]
impl AtmNeighbors {
    pub fn with_capacity(atoms: usize) -> Self {
        Self {
            rows: Vec::with_capacity(atoms),
            images: Vec::with_capacity(atoms),
        }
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
                let squared =
                    vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2];
                if dense || !(squared > cutoff2 || squared < Real::EPSILON) {
                    self.images.push(Image {
                        translation,
                        vector,
                        squared,
                    });
                }
            }
            if self.images.len() != start {
                self.rows.push(Row {
                    atom,
                    start,
                    end: self.images.len(),
                });
            }
        }
    }

    #[inline]
    pub fn row(&self, row: &Row) -> &[Image] {
        &self.images[row.start..row.end]
    }
}
