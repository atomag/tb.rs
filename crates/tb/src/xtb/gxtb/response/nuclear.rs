use crate::basis::BasisSet;
use mctc::env::Real;
use ndarray::{s, Array2, ArrayView2};
use std::collections::BTreeMap;
use std::ops::Range;

/// Store screened AO blocks by the atom and source that move them.
pub(crate) struct LocalFockTangents<const S: usize> {
    offsets: Vec<usize>,
    blocks: Vec<BTreeMap<usize, [Option<Array2<Real>>; S]>>,
}

impl<const S: usize> LocalFockTangents<S> {
    pub(crate) fn new(basis: &BasisSet) -> Self {
        let offsets = basis.ish_at.iter().map(|&sh| basis.iao_sh[sh])
            .chain(std::iter::once(basis.nao)).collect();
        let blocks = (0..basis.ish_at.len()).map(|_| BTreeMap::new()).collect();
        Self { offsets, blocks }
    }

    fn atom_range(&self, atom: usize) -> Range<usize> {
        self.offsets[atom]..self.offsets[atom + 1]
    }

    fn block(&mut self, atom: usize, partner: usize, source: usize) -> &mut Array2<Real> {
        let shape = (self.atom_range(atom).len(), self.atom_range(partner).len());
        self.blocks[atom].entry(partner).or_insert_with(|| std::array::from_fn(|_| None))[source]
            .get_or_insert_with(|| Array2::zeros(shape))
    }

    pub(crate) fn add(
        &mut self,
        atom: usize,
        source: usize,
        row: usize,
        col: usize,
        block: ArrayView2<'_, Real>,
        scale: Real,
    ) {
        if scale == 0.0 || block.iter().all(|&v| v == 0.0) {
            return;
        }
        let ao = self.atom_range(atom);
        let (row, col, block) = if ao.contains(&row) {
            (row, col, block)
        } else {
            (col, row, block.reversed_axes())
        };
        let partner = self.offsets.partition_point(|&i| i <= col) - 1;
        let (row, col) = (row - ao.start, col - self.offsets[partner]);
        let (nr, nc) = block.dim();
        self.block(atom, partner, source).slice_mut(s![row..row + nr, col..col + nc])
            .scaled_add(scale, &block);
    }

    pub(crate) fn add_diagonal(&mut self, atom: usize, source: usize, ao: usize, value: Real) {
        let i = ao - self.offsets[atom];
        self.block(atom, atom, source)[[i, i]] += value;
    }

    pub(crate) fn write(&self, matrix: &mut Array2<Real>, atom: usize, source: usize, scale: Real) {
        if scale == 0.0 {
            return;
        }
        let rows = self.atom_range(atom);
        for (&partner, sources) in &self.blocks[atom] {
            if let Some(block) = &sources[source] {
                let cols = self.atom_range(partner);
                matrix.slice_mut(s![rows.clone(), cols.clone()]).scaled_add(scale, block);
                if atom != partner {
                    matrix.slice_mut(s![cols, rows.clone()]).scaled_add(scale, &block.t());
                }
            }
        }
    }

    /// Contract a symmetric AO weight with each local tangent.
    pub(crate) fn contract(&self, weight: ArrayView2<'_, Real>) -> Array2<Real> {
        let mut response = Array2::zeros((self.blocks.len(), S));
        for (atom, neighbors) in self.blocks.iter().enumerate() {
            let rows = self.atom_range(atom);
            for (&partner, sources) in neighbors {
                let factor = if atom == partner { 1.0 } else { 2.0 };
                let weights = weight.slice(s![rows.clone(), self.atom_range(partner)]);
                for (source, block) in sources.iter().enumerate() {
                    if let Some(block) = block {
                        let scalar = block.iter().zip(&weights).map(|(&v, &w)| v * w).sum::<Real>();
                        response[[atom, source]] += factor * scalar;
                    }
                }
            }
        }
        response
    }
}
