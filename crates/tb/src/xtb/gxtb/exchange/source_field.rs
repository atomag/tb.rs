use super::*;

#[cfg(feature = "gxtb-audit")]
use crate::xtb::gxtb::audit::binary::exchange::{
    gxtb_get_kfock_hadamard_current_source_view, gxtb_onsite_fx_tensor_symv,
};

/// Scale factors used by the compact post-cluster symmetric cache update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PostClusterScales {
    pub diagonal: Real,
    pub symmetric_pair: Real,
    #[cfg(feature = "gxtb-audit")]
    pub vector_pair_pre_sign: Real,
}

#[inline]
pub(crate) fn post_cluster_scales(worker_scale: Real) -> Result<PostClusterScales> {
    if !worker_scale.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.0801667b scalar worker_scale must be finite, got {worker_scale}"
        )));
    }
    Ok(PostClusterScales {
        diagonal: -0.5 * worker_scale,
        symmetric_pair: -0.25 * worker_scale,
        #[cfg(feature = "gxtb-audit")]
        vector_pair_pre_sign: 0.25 * worker_scale,
    })
}

pub(crate) fn apply_post_cluster_symmetric_update(
    mut current_slice: ArrayViewMut2<'_, Real>,
    worker_scale: Real,
) -> Result<()> {
    if current_slice.nrows() != current_slice.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB fcn.0801667b current slice must be square, got {:?}",
            current_slice.raw_dim()
        )));
    }
    let scales = post_cluster_scales(worker_scale)?;
    for row in 0..current_slice.nrows() {
        for col in 0..current_slice.ncols() {
            if !current_slice[[row, col]].is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB fcn.0801667b current_slice({row},{col}) is invalid: {}",
                    current_slice[[row, col]]
                )));
            }
        }
    }

    for row in 0..current_slice.nrows() {
        let diagonal = current_slice[[row, row]] * scales.diagonal;
        if !diagonal.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB fcn.0801667b diagonal update ({row},{row}) is invalid: {diagonal}"
            )));
        }
        current_slice[[row, row]] = diagonal;
        for col in 0..row {
            let pair_value =
                scales.symmetric_pair * (current_slice[[row, col]] + current_slice[[col, row]]);
            if !pair_value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB fcn.0801667b symmetric update ({row},{col}) is invalid: {pair_value}"
                )));
            }
            current_slice[[row, col]] = pair_value;
            current_slice[[col, row]] = pair_value;
        }
    }
    Ok(())
}

/// Build a decompiled `get_kfock` source field by elementwise matrix product.
///
/// The x64 source-setup slice records direct stores into `iStack_920` where
/// values loaded from `var_760h` are multiplied by a second same-shaped matrix
/// before the recovered Hadamard clusters consume `iStack_920`. This helper
/// ports only that proven source-field primitive; the caller still owns the
/// paper-level meaning of each input matrix.
pub fn gxtb_source_field_elementwise_product(
    lhs: ArrayView2<'_, Real>,
    rhs: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    if lhs.dim() != rhs.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field product needs same-shaped matrices, got {:?} and {:?}",
            lhs.dim(),
            rhs.dim()
        )));
    }

    let mut out = Array2::zeros(lhs.dim());
    for (((row, col), &lhs_value), &rhs_value) in lhs.indexed_iter().zip(rhs.iter()) {
        if !lhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field lhs({row},{col}) must be finite, got {lhs_value}"
            )));
        }
        if !rhs_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field rhs({row},{col}) must be finite, got {rhs_value}"
            )));
        }
        let value = lhs_value * rhs_value;
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock source-field product({row},{col}) is invalid: {value}"
            )));
        }
        out[[row, col]] = value;
    }

    Ok(out)
}

/// Exact connected components of the joint AO support used by one KFOCK replay.
///
/// The released finite algorithm never creates a coupling outside the union of
/// the accepted overlap and density supports: every staged GEMM contains one
/// of those block-preserving operands and every local update is Hadamard or
/// overlap lowered.  Discovering that graph once avoids five independent
/// `O(nao^2)` support scans and lets every later stage omit only products that
/// contain a proven exact zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GxtbExactAoBlocks {
    pub(crate) nao: usize,
    pub(crate) blocks: Vec<Vec<usize>>,
    block_of_ao: Vec<usize>,
}

#[derive(Debug, Clone)]
struct ExactSupportDisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
    components: usize,
}

impl ExactSupportDisjointSet {
    fn new(size: usize) -> Self {
        Self {
            parent: (0..size).collect(),
            rank: vec![0; size],
            components: size,
        }
    }

    fn find(&mut self, node: usize) -> usize {
        let mut root = node;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut current = node;
        while self.parent[current] != current {
            let next = self.parent[current];
            self.parent[current] = root;
            current = next;
        }
        root
    }

    fn connected(&mut self, lhs: usize, rhs: usize) -> bool {
        self.find(lhs) == self.find(rhs)
    }

    fn union(&mut self, lhs: usize, rhs: usize) -> bool {
        let mut left = self.find(lhs);
        let mut right = self.find(rhs);
        if left == right {
            return false;
        }
        if self.rank[left] < self.rank[right] {
            std::mem::swap(&mut left, &mut right);
        }
        self.parent[right] = left;
        if self.rank[left] == self.rank[right] {
            self.rank[left] = self.rank[left].saturating_add(1);
        }
        self.components -= 1;
        true
    }

    fn component_count(&self) -> usize {
        self.components
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DaxpyScaleAxis {
    Row,
    Column,
}

impl DaxpyScaleAxis {
    fn name(self) -> &'static str {
        match self {
            Self::Row => "row",
            Self::Column => "column",
        }
    }

    fn ndarray_axis(self) -> ndarray::Axis {
        match self {
            Self::Row => ndarray::Axis(0),
            Self::Column => ndarray::Axis(1),
        }
    }

    fn extent(self, rows: usize, cols: usize) -> usize {
        match self {
            Self::Row => rows,
            Self::Column => cols,
        }
    }

    fn scale_index(self, row: usize, column: usize) -> usize {
        match self {
            Self::Row => row,
            Self::Column => column,
        }
    }
}

/// Square AO matrices recycled across the Fock builds of one geometry.
///
/// A fresh `nao^2` allocation is page-faulted and zeroed by the kernel on its
/// first touch, inside the GEMMs that write it; a recycled one is already
/// mapped. The SCF releases the pool when it exits.
#[derive(Debug, Default)]
pub(crate) struct GxtbMatrixPool(std::sync::Mutex<Vec<Array2<Real>>>);

impl Clone for GxtbMatrixPool {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl GxtbMatrixPool {
    /// Matrices kept between builds: the four a build retains (`P*S`,
    /// `0.5*S*P*S`, the first product and the cache) and four temporaries.
    const CAPACITY: usize = 8;

    fn take(&self, n: usize) -> Option<Array2<Real>> {
        let mut free = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let index = free.iter().position(|matrix| matrix.dim() == (n, n))?;
        Some(free.swap_remove(index))
    }

    /// An `n x n` matrix with unspecified values, for a caller that writes
    /// every element.
    pub(crate) fn scratch(&self, n: usize) -> Array2<Real> {
        self.take(n).unwrap_or_else(|| Array2::zeros((n, n)))
    }

    /// An `n x n` zero matrix.
    pub(crate) fn zeroed(&self, n: usize) -> Array2<Real> {
        let Some(mut matrix) = self.take(n) else {
            return Array2::zeros((n, n));
        };
        // A fill is a memset: a worker needs megabytes of it to repay the
        // cohort dispatch. At nao 330 one thread fills the 0.9 MB matrix.
        const ZERO_FILL_ELEMENTS_PER_WORKER: usize = 1 << 18;
        let workers = crate::parallel::thread_count(
            n.min(EXACT_BLOCK_ROW_CHUNKS),
            n * n,
            ZERO_FILL_ELEMENTS_PER_WORKER,
        );
        let data = matrix.as_slice_mut().expect("pooled matrices are standard layout");
        let rows: Vec<&mut [Real]> = data.chunks_mut(n.max(1) * n.div_ceil(EXACT_BLOCK_ROW_CHUNKS).max(1)).collect();
        crate::parallel::map_dynamic(rows, workers, |_, rows| rows.fill(0.0));
        matrix
    }

    /// Keep `matrix` for a later build when it is square and contiguous.
    pub(crate) fn recycle(&self, matrix: Array2<Real>) {
        if matrix.nrows() == 0 || matrix.nrows() != matrix.ncols() || !matrix.is_standard_layout() {
            return;
        }
        let mut free = self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if free.len() < Self::CAPACITY {
            free.push(matrix);
        }
    }

    pub(crate) fn clear(&self) {
        self.0.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
    }
}

/// Ordered exact-support panels shared by every overlap contraction.
/// Dense support coalesces into one panel; no size or density selector is used.
#[derive(Debug)]
pub(crate) struct GxtbPreparedOverlap {
    components: Vec<OverlapComponent>,
}

#[derive(Debug)]
struct OverlapComponent {
    contiguous: Option<std::ops::Range<usize>>,
    rows: Vec<OverlapPanel>,
    columns: Vec<OverlapPanel>,
    covers_rows: bool,
    covers_columns: bool,
}

#[derive(Debug)]
struct OverlapPanel {
    outer: std::ops::Range<usize>,
    inner: std::ops::Range<usize>,
}

impl OverlapComponent {
    // Fine inner bounds, wide output panels. Every panel GEMM repacks its
    // full shared operand (nao x inner), so narrow panels are bound by that
    // repacking rather than by FLOPs: on caffeine42 (nao 2772, 2026-12-07,
    // M4 Max, T=16) 64-wide panels saved 8% of the FLOPs but the Fock build
    // took 550 ms with faer and 279 ms with Accelerate; 512-wide panels take
    // 320 and 232 ms. These fixed grains apply to every component and density.
    const INNER_TILE: usize = 16;
    const OUTER_PANEL: usize = 512;

    fn new(indices: &[usize], overlap: ArrayView2<'_, Real>) -> Self {
        let contiguous = indices.first().zip(indices.last())
            .filter(|(first, last)| **last - **first + 1 == indices.len())
            .map(|(&first, &last)| first..last + 1);
        let owned;
        let overlap = if let Some(span) = &contiguous {
            overlap.slice(s![span.clone(), span.clone()])
        } else {
            owned = Array2::from_shape_fn((indices.len(), indices.len()),
                |(i, j)| overlap[[indices[i], indices[j]]]);
            owned.view()
        };
        let n = overlap.nrows();
        let tiles = n.div_ceil(Self::INNER_TILE);
        let mut rows = vec![n..0; tiles];
        let mut columns = vec![n..0; tiles];
        for (i, row) in rows.iter_mut().enumerate() {
            let row_span = i * Self::INNER_TILE..((i + 1) * Self::INNER_TILE).min(n);
            for (j, column) in columns.iter_mut().enumerate() {
                let col_span = j * Self::INNER_TILE..((j + 1) * Self::INNER_TILE).min(n);
                // A dense tile stops at its first nonzero. Only zero tiles
                // require inspecting every scalar, and no values are copied.
                if overlap.slice(s![row_span.clone(), col_span.clone()])
                    .iter().any(|&value| value != 0.0)
                {
                    row.start = row.start.min(col_span.start);
                    row.end = row.end.max(col_span.end);
                    column.start = column.start.min(row_span.start);
                    column.end = column.end.max(row_span.end);
                }
            }
        }
        let (row_panels, covers_rows) = Self::coalesce(&rows, &columns, n);
        let (column_panels, covers_columns) = Self::coalesce(&columns, &rows, n);
        Self { contiguous, rows: row_panels, columns: column_panels, covers_rows, covers_columns }
    }

    fn coalesce(
        bounds: &[std::ops::Range<usize>],
        transpose: &[std::ops::Range<usize>],
        n: usize,
    ) -> (Vec<OverlapPanel>, bool) {
        let mut panels: Vec<OverlapPanel> = Vec::new();
        let mut covered = true;
        let mut start = 0;
        let mut reach = 0;
        let mut inner = n..0;
        for (tile, (direct, reverse)) in bounds.iter().zip(transpose).enumerate() {
            inner.start = inner.start.min(direct.start);
            inner.end = inner.end.max(direct.end);
            // Density can connect separate overlap blocks. Split a wide panel
            // only if no overlap edge crosses the cut in either direction.
            // The two inner ranges then share no operand rows to repack.
            reach = reach.max(direct.end).max(reverse.end);
            let end = ((tile + 1) * Self::INNER_TILE).min(n);
            if reach > end && end % Self::OUTER_PANEL != 0 {
                continue;
            }
            let outer = start..end;
            start = end;
            let inner = std::mem::replace(&mut inner, n..0);
            if inner.is_empty() {
                covered = false;
                continue;
            }
            if let Some(previous) = panels.last_mut() {
                if previous.outer.end == outer.start && previous.inner == inner {
                    previous.outer.end = outer.end;
                    continue;
                }
            }
            panels.push(OverlapPanel { outer, inner });
        }
        (panels, covered)
    }

    fn product_into<const LEFT: bool, const SYMMETRIC: bool>(
        &self, lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>,
        mut out: ArrayViewMut2<'_, Real>, span: std::ops::Range<usize>, scale: Real,
    ) -> Result<()> {
        let error = |error: algebra::Error| Error::Linalg(error.to_string());
        let offset = span.start;
        if LEFT {
            for panel in &self.rows {
                let outer = offset + panel.outer.start..offset + panel.outer.end;
                let inner = offset + panel.inner.start..offset + panel.inner.end;
                crate::blas::gemm_into(
                    lhs.slice(s![outer.clone(), inner.clone()]),
                    rhs.slice(s![inner, span.clone()]),
                    out.slice_mut(s![outer, span.clone()]),
                ).map_err(error)?;
            }
        } else {
            for panel in &self.columns {
                let outer = offset + panel.outer.start..offset + panel.outer.end;
                let inner = offset + panel.inner.start..offset + panel.inner.end;
                let right = rhs.slice(s![inner.clone(), outer.clone()]);
                if SYMMETRIC {
                    crate::blas::gemm_lower_into(
                        lhs.slice(s![outer.clone(), inner.clone()]),
                        right,
                        out.slice_mut(s![outer.clone(), outer.clone()]),
                    ).map_err(error)?;
                    if outer.end < span.end {
                        crate::blas::gemm_into(
                            lhs.slice(s![outer.end..span.end, inner]),
                            right,
                            out.slice_mut(s![outer.end..span.end, outer]),
                        ).map_err(error)?;
                    }
                } else {
                    crate::blas::gemm_into(
                        lhs.slice(s![span.clone(), inner]), right,
                        out.slice_mut(s![span.clone(), outer]),
                    ).map_err(error)?;
                }
            }
            if SYMMETRIC {
                update_symmetric_pairs(
                    out.slice_mut(s![span.clone(), span]),
                    |_, _, lower, _| lower * scale,
                    |_, value| value * scale,
                );
            }
        }
        Ok(())
    }
}

/// Each row owns its diagonal and both entries of every pair below it.
/// Pass the upper entry by reference because a lower GEMM leaves it unspecified.
fn update_symmetric_pairs(
    mut out: ArrayViewMut2<'_, Real>,
    pair: impl Fn(usize, usize, Real, &Real) -> Real + Sync,
    diagonal: impl Fn(usize, Real) -> Real + Sync,
) {
    struct Base(*mut Real);
    // SAFETY: chunks write disjoint elements (see above) and finish before the
    // borrowed view expires.
    unsafe impl Sync for Base {}
    const COLUMN_TILE: usize = 64;
    let n = out.nrows();
    assert_eq!(n, out.ncols());
    let [row_stride, col_stride] = *out.strides() else { unreachable!("rank-two view") };
    let base = Base(out.as_mut_ptr());
    let base = &base;
    crate::parallel::map_chunks(EXACT_BLOCK_ROW_CHUNKS, exact_block_row_workers(n), |chunk| {
        let rows = crate::parallel::chunk_range(n, EXACT_BLOCK_ROW_CHUNKS, chunk);
        let at = |row: usize, col: usize| {
            // SAFETY: row, col < n index the view.
            unsafe { base.0.offset(row as isize * row_stride + col as isize * col_stride) }
        };
        // Column tiles keep the transposed writes of the chunk's rows in cache.
        for tile in (0..rows.end).step_by(COLUMN_TILE) {
            for row in rows.clone() {
                for col in tile..(tile + COLUMN_TILE).min(row) {
                    // SAFETY: `(row, col)` and `(col, row)` belong to this chunk.
                    unsafe {
                        let value = pair(row, col, *at(row, col), &*at(col, row));
                        *at(row, col) = value;
                        *at(col, row) = value;
                    }
                }
            }
        }
        for row in rows {
            // SAFETY: the diagonal element belongs to this chunk.
            unsafe { *at(row, row) = diagonal(row, *at(row, row)) };
        }
    });
}

impl GxtbPreparedOverlap {
    pub(crate) fn new(blocks: &GxtbExactAoBlocks, overlap: ArrayView2<'_, Real>) -> Self {
        let components: Vec<_> = blocks.blocks.iter()
            .map(|indices| OverlapComponent::new(indices, overlap)).collect();
        #[cfg(feature = "runtime-diagnostics")]
        if std::env::var_os("TB_DEBUG_GXTB_KFOCK_TIMING").is_some() {
            for (component, indices) in components.iter().zip(&blocks.blocks) {
                eprintln!(
                    "[GXTB_KFOCK_OVERLAP_PANELS] n={} component_n={} contiguous={:?} rows={:?} columns={:?}",
                    blocks.nao, indices.len(), component.contiguous, component.rows, component.columns,
                );
            }
        }
        Self { components }
    }

    fn product<const LEFT: bool, const SYMMETRIC: bool>(
        &self, blocks: &GxtbExactAoBlocks,
        lhs: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>, scale: Real, pool: &GxtbMatrixPool,
    ) -> Result<Array2<Real>> {
        blocks.validate_matrix_pair("prepared overlap product", lhs, rhs)?;
        // GEMM replaces each covered panel. Reflection completes the upper
        // triangle. A skipped panel or a gap between blocks still needs zeros.
        let full_write = match self.components.as_slice() {
            [component] => if LEFT { component.covers_rows } else { component.covers_columns },
            _ => false,
        };
        let mut out = if full_write { pool.scratch(blocks.nao) } else { pool.zeroed(blocks.nao) };
        for (component, indices) in self.components.iter().zip(&blocks.blocks) {
            if let Some(span) = &component.contiguous {
                component.product_into::<LEFT, SYMMETRIC>(
                    lhs, rhs, out.view_mut(), span.clone(), scale,
                )?;
            } else {
                let n = indices.len();
                let left = Array2::from_shape_fn((n, n), |(i, j)| lhs[[indices[i], indices[j]]]);
                let right = Array2::from_shape_fn((n, n), |(i, j)| rhs[[indices[i], indices[j]]]);
                let mut product = Array2::zeros((n, n));
                component.product_into::<LEFT, SYMMETRIC>(
                    left.view(), right.view(), product.view_mut(), 0..n, scale,
                )?;
                for (i, &row) in indices.iter().enumerate() {
                    for (j, &col) in indices.iter().enumerate() {
                        out[[row, col]] = product[[i, j]];
                    }
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn right_product(
        &self, blocks: &GxtbExactAoBlocks,
        lhs: ArrayView2<'_, Real>, overlap: ArrayView2<'_, Real>, pool: &GxtbMatrixPool,
    ) -> Result<Array2<Real>> {
        self.product::<false, false>(blocks, lhs, overlap, 1.0, pool)
    }

    pub(crate) fn left_product(
        &self, blocks: &GxtbExactAoBlocks,
        overlap: ArrayView2<'_, Real>, rhs: ArrayView2<'_, Real>, pool: &GxtbMatrixPool,
    ) -> Result<Array2<Real>> {
        self.product::<true, false>(blocks, overlap, rhs, 1.0, pool)
    }

    /// `scale * lhs * overlap` for a product known to be symmetric: only the
    /// lower triangle is multiplied. A power-of-two `scale` gives the bits of
    /// scaling the unscaled product.
    pub(crate) fn symmetric_right_product(
        &self, blocks: &GxtbExactAoBlocks,
        lhs: ArrayView2<'_, Real>, overlap: ArrayView2<'_, Real>, scale: Real, pool: &GxtbMatrixPool,
    ) -> Result<Array2<Real>> {
        self.product::<false, true>(blocks, lhs, overlap, scale, pool)
    }
}

#[cfg(test)]
mod prepared_overlap_tests {
    use super::*;

    #[test]
    fn support_merge_keeps_unchanged_blocks_and_accepts_reverse_edges() {
        let mut p = Array2::eye(6);
        let mut s = Array2::eye(6);
        p[[0, 3]] = 1.0;
        p[[1, 4]] = 1.0;
        p[[2, 5]] = 1.0;
        let blocks = GxtbExactAoBlocks::from_joint_support(p.view(), s.view()).unwrap();
        assert!(blocks.merged_with_joint_support(p.view(), s.view()).unwrap().is_none());
        s[[4, 3]] = 1.0;
        let merged = blocks.merged_with_joint_support(p.view(), s.view()).unwrap().unwrap();
        assert_eq!(merged.blocks, [vec![0, 1, 3, 4], vec![2, 5]]);
        p[[5, 1]] = 1.0;
        let joined = merged.merged_with_joint_support(p.view(), s.view()).unwrap().unwrap();
        assert_eq!(joined, GxtbExactAoBlocks::from_joint_support(p.view(), s.view()).unwrap());
    }

    #[test]
    fn dense_density_preserves_separate_overlap_panels_and_empty_spans() {
        let tile = OverlapComponent::INNER_TILE;
        let n = 3 * tile + 1;
        let density = Array2::from_shape_fn((n, n), |(i, j)| (i + j + 1) as Real);
        let mut overlap = Array2::eye(n);
        for i in tile..2 * tile {
            overlap[[i, i]] = 0.0;
        }
        let blocks = GxtbExactAoBlocks::from_joint_support(density.view(), overlap.view()).unwrap();
        assert_eq!(blocks.blocks.len(), 1);
        let prepared = GxtbPreparedOverlap::new(&blocks, overlap.view());
        let component = &prepared.components[0];
        for panels in [&component.columns, &component.rows] {
            let ranges: Vec<_> = panels.iter().map(|p| p.outer.clone()).collect();
            assert_eq!(ranges, [0..tile, 2 * tile..3 * tile, 3 * tile..n]);
            assert!(panels.iter().all(|panel| panel.inner == panel.outer));
        }
        let pool = GxtbMatrixPool::default();
        for _ in 0..3 {
            pool.recycle(Array2::from_elem((n, n), -1.0));
        }
        let ps = prepared.right_product(&blocks, density.view(), overlap.view(), &pool).unwrap();
        let sp = prepared.left_product(&blocks, overlap.view(), density.view(), &pool).unwrap();
        let half = prepared.symmetric_right_product(&blocks, ps.t(), overlap.view(), 0.5, &pool).unwrap();
        for ((i, j), &value) in density.indexed_iter() {
            assert_eq!(ps[[i, j]], value * overlap[[j, j]]);
            assert_eq!(sp[[i, j]], overlap[[i, i]] * value);
            assert_eq!(half[[i, j]], 0.5 * sp[[i, j]] * overlap[[j, j]]);
        }
        // A single edge in the reverse direction prevents an interior cut.
        overlap[[n - 1, 0]] = 1.0;
        let bridged = GxtbPreparedOverlap::new(&blocks, overlap.view());
        assert_eq!(bridged.components[0].rows[0].outer, 0..n);
        assert_eq!(bridged.components[0].columns[0].outer, 0..n);
    }

    fn assert_matrix_close(actual: &Array2<Real>, expected: &Array2<Real>, label: &str) {
        assert_eq!(actual.dim(), expected.dim(), "{label}");
        let scale = expected.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()));
        let error = actual
            .iter()
            .zip(expected)
            .fold(0.0_f64, |acc, (lhs, rhs)| acc.max((lhs - rhs).abs()));
        assert!(error <= 1.0e-13 * scale, "{label}: max error {error:e}, scale {scale:e}");
    }

    /// Prepared overlap panels must reproduce the exact block products for
    /// offset contiguous, noncontiguous (parity), dense, and sparse
    /// nonsymmetric supports.
    #[test]
    fn prepared_overlap_products_match_exact_block_products() {
        let split = 67;
        let offset_n = 145;
        let same_component = |i: usize, j: usize| (i < split) == (j < split);
        let parity_n = 35;
        let mut cases = vec![
            (
                "offset contiguous",
                Array2::from_shape_fn((offset_n, offset_n), |(i, j)| {
                    if same_component(i, j) { ((i + j) % 17 + 1) as Real / 64.0 } else { 0.0 }
                }),
                Array2::from_shape_fn((offset_n, offset_n), |(i, j)| {
                    if same_component(i, j) && i.abs_diff(j) <= 2 {
                        ((i + j) % 11 + 1) as Real / 32.0
                    } else { 0.0 }
                }),
                true,
            ),
            (
                "noncontiguous parity",
                Array2::from_shape_fn((parity_n, parity_n), |(i, j)| {
                    if i % 2 == j % 2 { ((i + j) % 7 + 1) as Real / 16.0 } else { 0.0 }
                }),
                Array2::from_shape_fn((parity_n, parity_n), |(i, j)| {
                    if i % 2 == j % 2 && i.abs_diff(j) <= 2 {
                        ((i + j) % 11 + 1) as Real / 32.0
                    } else { 0.0 }
                }),
                true,
            ),
        ];
        for n in [17, 512] {
            cases.push((
                if n == 17 { "dense nonsymmetric" } else { "sparse nonsymmetric" },
                Array2::from_shape_fn((n, n), |(i, j)| ((i + 2 * j) % 7 + 1) as Real / 32.0),
                Array2::from_shape_fn((n, n), |(i, j)| {
                    if n == 17 || j == i || j == (i + 3) % n {
                        ((i * 7 + j * 3) % 19 + 1) as Real / 64.0
                    } else { 0.0 }
                }),
                false,
            ));
        }

        for (label, density, overlap, symmetric) in cases {
            let blocks = GxtbExactAoBlocks::from_joint_support(density.view(), overlap.view()).unwrap();
            let prepared = GxtbPreparedOverlap::new(&blocks, overlap.view());
            match label {
                "offset contiguous" => {
                    assert_eq!(prepared.components.len(), 2);
                    assert_eq!(prepared.components[1].contiguous, Some(split..offset_n));
                }
                "noncontiguous parity" => assert_eq!(blocks.blocks.len(), 2),
                _ => {}
            }
            let pool = GxtbMatrixPool::default();
            let ps = prepared.right_product(&blocks, density.view(), overlap.view(), &pool).unwrap();
            assert_matrix_close(&ps, &blocks.product(density.view(), overlap.view()).unwrap(), label);
            assert_matrix_close(
                &prepared.left_product(&blocks, overlap.view(), density.view(), &pool).unwrap(),
                &blocks.product(overlap.view(), density.view()).unwrap(),
                label,
            );
            if symmetric {
                let full = blocks.symmetric_product(ps.t(), overlap.view()).unwrap();
                for scale in [1.0, 0.5] {
                    assert_matrix_close(
                        &prepared
                            .symmetric_right_product(&blocks, ps.t(), overlap.view(), scale, &pool)
                            .unwrap(),
                        &(&full * scale),
                        label,
                    );
                }
            }
        }
    }
}

impl GxtbExactAoBlocks {
    /// The caller overwrites every entry in each block, including exact zeros.
    pub(crate) fn block_destination(&self, pool: &GxtbMatrixPool) -> Array2<Real> {
        if self.blocks.len() == 1 {
            pool.scratch(self.nao)
        } else {
            pool.zeroed(self.nao)
        }
    }

    // The support partition is immutable until a density merges components.
    fn from_blocks(nao: usize, blocks: Vec<Vec<usize>>) -> Self {
        let mut block_of_ao = vec![usize::MAX; nao];
        for (block, indices) in blocks.iter().enumerate() {
            for &row in indices {
                block_of_ao[row] = block;
            }
        }
        Self { nao, blocks, block_of_ao }
    }

    pub(crate) fn from_joint_support(
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<Self> {
        if lhs.nrows() != lhs.ncols() || rhs.dim() != lhs.dim() {
            return Err(Error::InvalidInput(format!(
                "g-xTB exact AO blocks need same-shaped square matrices, got {:?} and {:?}",
                lhs.dim(),
                rhs.dim()
            )));
        }
        let n = lhs.nrows();
        let mut sets = ExactSupportDisjointSet::new(n);

        // The support graph is undirected even when a diagnostic caller
        // supplies a nonsymmetric matrix: either orientation establishes the
        // same connected component. Scan each pair once and stop as soon as
        // the graph is connected.
        'support: for row in 0..n {
            for col in row + 1..n {
                let coupled = lhs[[row, col]] != 0.0
                    || lhs[[col, row]] != 0.0
                    || rhs[[row, col]] != 0.0
                    || rhs[[col, row]] != 0.0;
                if coupled && sets.union(row, col) && sets.component_count() == 1 {
                    break 'support;
                }
            }
        }
        if n > 0 && sets.component_count() == 1 {
            return Ok(Self::from_blocks(n, vec![(0..n).collect()]));
        }
        let mut root_to_block = vec![usize::MAX; n];
        let mut blocks = Vec::<Vec<usize>>::new();
        for index in 0..n {
            let root = sets.find(index);
            let block = if root_to_block[root] == usize::MAX {
                let block = blocks.len();
                root_to_block[root] = block;
                blocks.push(Vec::new());
                block
            } else {
                root_to_block[root]
            };
            blocks[block].push(index);
        }
        Ok(Self::from_blocks(n, blocks))
    }

    /// Merge newly observed exact support into an already discovered
    /// partition. The partition can only become coarser, so reuse across SCF
    /// cycles never suppresses a coupling that appears in a later density.
    /// Return `None` when the caller can keep the existing partition.
    pub(crate) fn merged_with_joint_support(
        &self,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<Option<Self>> {
        self.validate_matrix_pair("support merge", lhs, rhs)?;
        if self.blocks.len() <= 1 {
            return Ok(None);
        }

        let nblocks = self.blocks.len();
        let block_of_ao = &self.block_of_ao;
        let mut sets = ExactSupportDisjointSet::new(nblocks);

        // Keep the AO row order so early bridges can connect the whole graph.
        // Each block cursor skips columns already visited in earlier rows.
        let mut cursors = vec![0; nblocks];
        for (row, &row_block) in block_of_ao.iter().enumerate() {
            cursors[row_block] += 1;
            for (col_block, columns) in self.blocks.iter().enumerate() {
                if row_block == col_block || sets.connected(row_block, col_block) {
                    continue;
                }
                let coupled = columns[cursors[col_block]..].iter().any(|&col| {
                    lhs[[row, col]] != 0.0 || lhs[[col, row]] != 0.0
                        || rhs[[row, col]] != 0.0 || rhs[[col, row]] != 0.0
                });
                if coupled && sets.union(row_block, col_block) && sets.component_count() == 1 {
                    return Ok(Some(Self::from_blocks(self.nao, vec![(0..self.nao).collect()])));
                }
            }
        }
        if sets.component_count() == nblocks {
            return Ok(None);
        }

        let mut root_to_block = vec![usize::MAX; nblocks];
        let mut blocks = Vec::<Vec<usize>>::new();
        for index in 0..self.nao {
            let root = sets.find(block_of_ao[index]);
            let block = if root_to_block[root] == usize::MAX {
                let block = blocks.len();
                root_to_block[root] = block;
                blocks.push(Vec::new());
                block
            } else {
                root_to_block[root]
            };
            blocks[block].push(index);
        }
        Ok(Some(Self::from_blocks(self.nao, blocks)))
    }

    fn validate_matrix_pair(
        &self,
        label: &str,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<()> {
        let expected = (self.nao, self.nao);
        if lhs.dim() != expected || rhs.dim() != expected {
            return Err(Error::InvalidInput(format!(
                "g-xTB exact AO block {label} needs matrices {expected:?}, got {:?} and {:?}",
                lhs.dim(),
                rhs.dim()
            )));
        }
        Ok(())
    }

    pub(crate) fn product(
        &self,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        self.validate_matrix_pair("product", lhs, rhs)?;
        let mut product = Array2::<Real>::zeros((self.nao, self.nao));
        if self.blocks.len() <= 1 {
            Self::product_into(lhs, rhs, product.view_mut())?;
            return Ok(product);
        }

        for indices in &self.blocks {
            let contiguous = indices
                .first()
                .zip(indices.last())
                .filter(|(first, last)| **last - **first + 1 == indices.len())
                .map(|(first, last)| (*first, *last + 1));
            if let Some((start, end)) = contiguous {
                Self::product_into(
                    lhs.slice(s![start..end, start..end]),
                    rhs.slice(s![start..end, start..end]),
                    product.slice_mut(s![start..end, start..end]),
                )?;
                continue;
            }

            let size = indices.len();
            let left =
                Array2::from_shape_fn((size, size), |(row, col)| lhs[[indices[row], indices[col]]]);
            let right =
                Array2::from_shape_fn((size, size), |(row, col)| rhs[[indices[row], indices[col]]]);
            let mut block = Array2::<Real>::zeros((size, size));
            Self::product_into(left.view(), right.view(), block.view_mut())?;
            for (local_row, &row) in indices.iter().enumerate() {
                for (local_col, &col) in indices.iter().enumerate() {
                    product[[row, col]] = block[[local_row, local_col]];
                }
            }
        }
        Ok(product)
    }

    /// Multiply a block-preserving pair whose product is known to be
    /// symmetric, computing only its lower triangle and reflecting that result.
    pub(crate) fn symmetric_product(
        &self,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<Array2<Real>> {
        self.validate_matrix_pair("symmetric product", lhs, rhs)?;
        let mut product = Array2::<Real>::zeros((self.nao, self.nao));
        if self.blocks.len() <= 1 {
            Self::symmetric_product_into(lhs, rhs, product.view_mut())?;
            return Ok(product);
        }

        for indices in &self.blocks {
            let contiguous = indices
                .first()
                .zip(indices.last())
                .filter(|(first, last)| **last - **first + 1 == indices.len())
                .map(|(first, last)| (*first, *last + 1));
            if let Some((start, end)) = contiguous {
                Self::symmetric_product_into(
                    lhs.slice(s![start..end, start..end]),
                    rhs.slice(s![start..end, start..end]),
                    product.slice_mut(s![start..end, start..end]),
                )?;
                continue;
            }

            let size = indices.len();
            let left =
                Array2::from_shape_fn((size, size), |(row, col)| lhs[[indices[row], indices[col]]]);
            let right =
                Array2::from_shape_fn((size, size), |(row, col)| rhs[[indices[row], indices[col]]]);
            let mut block = Array2::<Real>::zeros((size, size));
            Self::symmetric_product_into(left.view(), right.view(), block.view_mut())?;
            for (local_row, &row) in indices.iter().enumerate() {
                for (local_col, &col) in indices.iter().enumerate() {
                    product[[row, col]] = block[[local_row, local_col]];
                }
            }
        }
        Ok(product)
    }

    pub(crate) fn add_scaled_product(
        &self,
        target: &mut Array2<Real>,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
        alpha: Real,
    ) -> Result<()> {
        self.validate_matrix_pair("scaled product", lhs, rhs)?;
        if target.dim() != (self.nao, self.nao) || !alpha.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB exact AO scaled product needs a ({},{}) target and finite alpha, got {:?} and {alpha}",
                self.nao,
                self.nao,
                target.dim(),
            )));
        }
        if self.blocks.len() <= 1 {
            crate::blas::gemm_update_into(lhs, rhs, target.view_mut(), alpha, 1.0).map_err(
                |error| {
                    Error::Linalg(format!(
                        "g-xTB KFOCK exact AO scaled product failed: {error}"
                    ))
                },
            )?;
            return Ok(());
        }

        for indices in &self.blocks {
            let contiguous = indices
                .first()
                .zip(indices.last())
                .filter(|(first, last)| **last - **first + 1 == indices.len())
                .map(|(first, last)| (*first, *last + 1));
            if let Some((start, end)) = contiguous {
                crate::blas::gemm_update_into(
                    lhs.slice(s![start..end, start..end]),
                    rhs.slice(s![start..end, start..end]),
                    target.slice_mut(s![start..end, start..end]),
                    alpha,
                    1.0,
                )
                .map_err(|error| {
                    Error::Linalg(format!(
                        "g-xTB KFOCK exact AO scaled block product failed: {error}"
                    ))
                })?;
                continue;
            }

            let size = indices.len();
            let left =
                Array2::from_shape_fn((size, size), |(row, col)| lhs[[indices[row], indices[col]]]);
            let right =
                Array2::from_shape_fn((size, size), |(row, col)| rhs[[indices[row], indices[col]]]);
            let mut block = Array2::<Real>::zeros((size, size));
            Self::product_into(left.view(), right.view(), block.view_mut())?;
            for (local_row, &row) in indices.iter().enumerate() {
                for (local_col, &col) in indices.iter().enumerate() {
                    target[[row, col]] += alpha * block[[local_row, local_col]];
                }
            }
        }
        Ok(())
    }

    fn product_into(
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
        product: ArrayViewMut2<'_, Real>,
    ) -> Result<()> {
        crate::blas::gemm_into(lhs, rhs, product).map_err(|error| {
            Error::Linalg(format!(
                "g-xTB KFOCK exact AO block product failed: {error}"
            ))
        })
    }

    fn symmetric_product_into(
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
        mut product: ArrayViewMut2<'_, Real>,
    ) -> Result<()> {
        crate::blas::gemm_lower_into(lhs, rhs, product.view_mut()).map_err(|error| {
            Error::Linalg(format!(
                "g-xTB KFOCK exact AO block symmetric product failed: {error}"
            ))
        })?;
        for row in 0..product.nrows() {
            for col in 0..row {
                product[[col, row]] = product[[row, col]];
            }
        }
        Ok(())
    }

    pub(crate) fn can_reuse_symmetric_reverse_product(
        &self,
        lhs: ArrayView2<'_, Real>,
        rhs: ArrayView2<'_, Real>,
    ) -> Result<bool> {
        self.validate_matrix_pair("symmetric reverse product reuse", lhs, rhs)?;
        Ok(matrix_is_symmetric_within_roundoff(lhs) && matrix_is_symmetric_within_roundoff(rhs))
    }

    // Keep the pair-loop invariants visible to each caller so dimensions,
    // strides, and basis pointers are hoisted instead of reloaded per AO pair.
    #[cfg(all(test, feature = "gxtb-audit"))]
    #[inline(always)]
    pub(crate) fn for_each_pair(
        &self,
        mut visit: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        for indices in &self.blocks {
            for &row in indices {
                for &col in indices {
                    visit(row, col)?;
                }
            }
        }
        Ok(())
    }

    /// Visit every block row of `target` once: `visit(row, columns, target_row)`
    /// receives the row's ascending block columns and the whole row. Rows run
    /// over fixed chunks, and each element is written by the chunk owning its
    /// row, so the pass gives the same bits for any `TB_THREADS`.
    pub(crate) fn par_rows_mut(
        &self,
        target: &mut Array2<Real>,
        visit: impl Fn(usize, &[usize], &mut [Real]) -> Result<()> + Sync,
    ) -> Result<()> {
        self.par_rows_mut_n([target], |row, columns, [target]| visit(row, columns, target))
    }

    /// `target += scale * source` over whole rows, in parallel: the bits of
    /// `target += &(source * scale)`.
    pub(crate) fn par_add_scaled(
        &self,
        target: &mut Array2<Real>,
        source: ArrayView2<'_, Real>,
        scale: Real,
    ) -> Result<()> {
        self.validate_matrix_pair("scaled add", target.view(), source)?;
        self.par_rows_mut(target, |row, _, target| {
            for (value, &add) in target.iter_mut().zip(source.row(row)) {
                *value += add * scale;
            }
            Ok(())
        })
    }

    /// [`Self::par_rows_mut`] over the same row of `K` targets at once.
    pub(crate) fn par_rows_mut_n<const K: usize>(
        &self,
        mut targets: [&mut Array2<Real>; K],
        visit: impl Fn(usize, &[usize], [&mut [Real]; K]) -> Result<()> + Sync,
    ) -> Result<()> {
        let n = self.nao;
        if let Some(target) = targets.iter().find(|target| target.dim() != (n, n)) {
            return Err(Error::InvalidInput(format!(
                "g-xTB exact AO row pass needs ({n},{n}) targets, got {:?}",
                target.dim()
            )));
        }
        let row_block = &self.block_of_ao;
        let visit_rows = |span: std::ops::Range<usize>, mut rows: [&mut [Real]; K]| -> Result<()> {
            for row in span.clone() {
                if let Some(columns) = self.blocks.get(row_block[row]) {
                    let offset = (row - span.start) * n;
                    visit(row, columns, rows.each_mut().map(|rows| &mut rows[offset..][..n]))?;
                }
            }
            Ok(())
        };
        if targets.iter().any(|target| !target.is_standard_layout()) {
            for row in 0..n {
                let mut owned: [Vec<Real>; K] = std::array::from_fn(|k| targets[k].row(row).to_vec());
                visit_rows(row..row + 1, owned.each_mut().map(|owned| owned.as_mut_slice()))?;
                for (target, owned) in targets.iter_mut().zip(&owned) {
                    target.row_mut(row).assign(&ndarray::ArrayView1::from(owned));
                }
            }
            return Ok(());
        }
        let mut rest = targets.map(|target| target.as_slice_mut().expect("standard layout"));
        let workers = exact_block_row_workers(n);
        if workers == 1 {
            return visit_rows(0..n, rest);
        }
        let count = n.min(EXACT_BLOCK_ROW_CHUNKS);
        let mut chunks = Vec::with_capacity(count);
        for chunk in 0..count {
            let span = crate::parallel::chunk_range(n, count, chunk);
            let heads = rest.each_mut().map(|data| {
                let (head, tail) = std::mem::take(data).split_at_mut(span.len() * n);
                *data = tail;
                head
            });
            chunks.push((span, heads));
        }
        crate::parallel::map_dynamic(chunks, workers, |_, (span, rows)| {
            visit_rows(span, rows)
        })
        .into_iter()
        .collect()
    }

    fn scaled_axis_daxpy(
        &self,
        target: &mut Array2<Real>,
        source: ArrayView2<'_, Real>,
        scales: ArrayView1<'_, Real>,
        prefactor: Real,
        axis: DaxpyScaleAxis,
        product: Option<ArrayView2<'_, Real>>,
    ) -> Result<()> {
        let axis_name = axis.name();
        let label = format!("{axis_name} DAXPY");
        self.validate_matrix_pair(&label, target.view(), source)?;
        if let Some(product) = product {
            self.validate_matrix_pair("scaled add", target.view(), product)?;
        }
        if scales.len() != self.nao || !prefactor.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB exact AO block {axis_name} DAXPY needs {} finite scales/prefactor, got {} and {prefactor}",
                self.nao,
                scales.len()
            )));
        }
        for (index, &scale) in scales.iter().enumerate() {
            if !scale.is_finite() || !(prefactor * scale).is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB exact AO block {axis_name} DAXPY scale {index} is invalid: {scale}"
                )));
            }
        }
        self.par_rows_mut(target, |row, columns, target| {
            for &column in columns {
                // Keep the rounded GEMM result separate from the row correction.
                if let Some(product) = product {
                    target[column] += product[[row, column]];
                }
                let scale = scales[axis.scale_index(row, column)];
                target[column] += prefactor * scale * source[[row, column]];
            }
            Ok(())
        })
    }

    pub(crate) fn scaled_column_daxpy(
        &self,
        target: &mut Array2<Real>,
        source: ArrayView2<'_, Real>,
        column_scales: ArrayView1<'_, Real>,
        prefactor: Real,
    ) -> Result<()> {
        self.scaled_axis_daxpy(
            target,
            source,
            column_scales,
            prefactor,
            DaxpyScaleAxis::Column,
            None,
        )
    }

    pub(crate) fn scaled_row_daxpy(
        &self,
        target: &mut Array2<Real>,
        source: ArrayView2<'_, Real>,
        row_scales: ArrayView1<'_, Real>,
        prefactor: Real,
        product: Option<ArrayView2<'_, Real>>,
    ) -> Result<()> {
        self.scaled_axis_daxpy(target, source, row_scales, prefactor, DaxpyScaleAxis::Row, product)
    }

    pub(crate) fn symmetric_worker_update(
        &self,
        target: &mut Array2<Real>,
        worker_scale: Real,
        pool: &GxtbMatrixPool,
    ) -> Result<()> {
        self.symmetric_worker_update_with(target, worker_scale, pool, |_, _, value| value)
    }

    pub(crate) fn symmetric_worker_update_with(
        &self,
        target: &mut Array2<Real>,
        worker_scale: Real,
        pool: &GxtbMatrixPool,
        finish: impl Fn(usize, usize, Real) -> Real + Sync,
    ) -> Result<()> {
        self.validate_matrix_pair("symmetric worker", target.view(), target.view())?;
        let scales = post_cluster_scales(worker_scale)?;
        if exact_block_row_workers(self.nao) == 1 {
            // A single worker can consume each unordered pair once in place.
            for columns in &self.blocks {
                for (k, &high) in columns.iter().enumerate() {
                    target[[high, high]] = finish(high, high, target[[high, high]] * scales.diagonal);
                    for &low in &columns[..k] {
                        let sum = target[[high, low]] + target[[low, high]];
                        let value = finish(high, low, scales.symmetric_pair * sum);
                        target[[high, low]] = value;
                        target[[low, high]] = value;
                    }
                }
            }
            return Ok(());
        }
        if self.blocks.len() == 1 {
            // The full triangle belongs to one block. Consume each pair once
            // without a second matrix or a second evaluation of the handoff.
            update_symmetric_pairs(
                target.view_mut(),
                |high, low, lower, upper| finish(high, low, scales.symmetric_pair * (lower + *upper)),
                |row, value| finish(row, row, value * scales.diagonal),
            );
            return Ok(());
        }
        // Out of place so rows run in parallel: both mirror entries evaluate
        // `finish(high, low, ...)` on the same inputs, so each pair keeps the
        // value the serial lower-triangle sweep wrote. Every block row is
        // written whole, and the blocks cover every row.
        let owned = std::mem::replace(target, pool.scratch(self.nao));
        let source = owned.as_standard_layout();
        let n = self.nao;
        let values = source.as_slice().expect("standard-layout matrix is contiguous");
        self.par_rows_mut(target, |row, columns, out| {
            out.copy_from_slice(&values[row * n..][..n]);
            for &col in columns {
                out[col] = if col == row {
                    finish(row, row, values[row * n + row] * scales.diagonal)
                } else {
                    let (high, low) = if row > col { (row, col) } else { (col, row) };
                    finish(
                        high,
                        low,
                        scales.symmetric_pair * (values[high * n + low] + values[low * n + high]),
                    )
                };
            }
            Ok(())
        })?;
        drop(source);
        pool.recycle(owned);
        Ok(())
    }
}

/// Fixed AO row chunks of exact-block element passes.
const EXACT_BLOCK_ROW_CHUNKS: usize = 128;
/// Matrix elements (a few ns each) per worker of an element pass, about
/// 100 us. At 120 atoms (nao 330, 2026-12-07, M4 Max, T=16) the 65_536 floor
/// ran the passes on one thread (dense_fock 2.0 ms/call); this floor gives
/// three workers (1.25 ms/call, below the 1.31 ms of an 8_192 floor).
const EXACT_BLOCK_ELEMENTS_PER_WORKER: usize = 32_768;

fn exact_block_row_workers(nao: usize) -> usize {
    crate::parallel::thread_count(
        nao.min(EXACT_BLOCK_ROW_CHUNKS),
        nao * nao,
        EXACT_BLOCK_ELEMENTS_PER_WORKER,
    )
}

fn matrix_is_symmetric_within_roundoff(matrix: ArrayView2<'_, Real>) -> bool {
    const TILE: usize = 64;
    let n = matrix.nrows();
    if n != matrix.ncols() {
        return false;
    }
    let mut max_abs = 0.0_f64;
    let mut max_asymmetry = 0.0_f64;
    // Max reductions are order independent; scan cache tiles so the
    // transposed reads stay resident.
    for row_block in (0..n).step_by(TILE) {
        let row_end = (row_block + TILE).min(n);
        for col_block in (row_block..n).step_by(TILE) {
            let col_end = (col_block + TILE).min(n);
            for row in row_block..row_end {
                for col in col_block.max(row + 1)..col_end {
                    let upper = matrix[[row, col]];
                    let lower = matrix[[col, row]];
                    max_abs = max_abs.max(upper.abs()).max(lower.abs());
                    max_asymmetry = max_asymmetry.max((upper - lower).abs());
                }
            }
        }
    }
    max_asymmetry <= 32.0 * f64::EPSILON * max_abs.max(1.0)
}

/// Build the recovered `iStack_920` product source from `var_760`.
///
/// x64 `get_kfock` has two direct elementwise-product store blocks at lines
/// 2084 and 2254 where the current `var_760` row is multiplied by a companion
/// source row and stored into `iStack_920`. The companion descriptor differs
/// between optimized branches, so callers keep that source explicit; this
/// helper names the recovered destination and ports only the reviewed
/// `iStack_920[row,col] = var_760[row,col] * source[row,col]` semantics.
pub fn gxtb_get_kfock_density_overlap_product_source(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    source_factor: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_elementwise_product(density_overlap_source_matrix, source_factor)
}

/// Descriptor for the x64 `get_kfock` RHS source-factor view used by the
/// `var_760h -> iStack_920` elementwise-product stores.
///
/// The reviewed line-2084/2254 stores multiply each `var_760` element by a
/// same-shaped source operand rooted in the `var_4a0h` descriptor chain. This
/// type lowers only the already recovered Fortran descriptor arithmetic into a
/// Rust slice view; it is not yet the paper-level onsite-RI/BO chemistry label.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockSourceFactorDescriptorInput {
    pub base_offset: usize,
    pub rows: usize,
    pub cols: usize,
    pub row_stride: isize,
    pub col_stride: isize,
}

/// Select the decompiled RHS source-factor view for the recovered
/// `iStack_920 = var_760 * source_factor` product.
///
/// This ports the descriptor-selection part of the x64 line-2084/2254 product
/// blocks while keeping the final BO/onsite-RI meaning explicit. The returned
/// view may be strided; callers that consume it through
/// [`gxtb_get_kfock_density_overlap_product_source`] get the finite-value checks at
/// the multiplication boundary.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_density_overlap_product_factor_view<'a>(
    data: &'a [Real],
    input: GxtbKfockSourceFactorDescriptorInput,
) -> Result<ArrayView2<'a, Real>> {
    gxtb_get_kfock_hadamard_current_source_view(
        data,
        "g-xTB get_kfock iStack_920 source-factor descriptor",
        input.base_offset,
        input.rows,
        input.cols,
        input.row_stride,
        input.col_stride,
    )
}

/// Build `iStack_920` from `var_760` and a descriptor-selected source factor.
///
/// This removes one more caller-side ambiguity from the decompile-to-Rust path:
/// the caller still provides the backing source data, but the x64 descriptor
/// offsets/strides now decide which AO block is multiplied into `iStack_920`.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_density_overlap_product_source_from_factor_descriptor(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    source_factor_data: &[Real],
    source_factor: GxtbKfockSourceFactorDescriptorInput,
) -> Result<Array2<Real>> {
    let source_factor =
        gxtb_get_kfock_density_overlap_product_factor_view(source_factor_data, source_factor)?;
    gxtb_get_kfock_density_overlap_product_source(density_overlap_source_matrix, source_factor)
}

/// Safe Rust source-field port of the closed g-xTB `wrap_daxpy` call.
///
/// The x64 finite `get_kfock` source setup calls
/// `tblite_blas_level1_mp_wrap_daxpy_` before the final source-field BLAS
/// products. This keeps the BLAS level-1 primitive explicit as
/// `Y := alpha * X + Y`, without relying on external BLAS.
pub fn gxtb_source_field_daxpy(
    xvec: ArrayView1<'_, Real>,
    yvec: ArrayView1<'_, Real>,
    alpha: Real,
) -> Result<Array1<Real>> {
    if xvec.len() != yvec.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field daxpy needs same-length vectors, got X={} Y={}",
            xvec.len(),
            yvec.len()
        )));
    }
    if !alpha.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field daxpy needs finite alpha, got {alpha}"
        )));
    }

    let mut out = Array1::zeros(xvec.len());
    for (index, (&x_value, &y_value)) in xvec.iter().zip(yvec.iter()).enumerate() {
        if !x_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field daxpy X({index}) must be finite, got {x_value}"
            )));
        }
        if !y_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field daxpy Y({index}) must be finite, got {y_value}"
            )));
        }
        let value = alpha * x_value + y_value;
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock source-field daxpy result({index}) is invalid: {value}"
            )));
        }
        out[index] = value;
    }

    Ok(out)
}

/// Apply the recovered `get_kfock` column-scaled DAXPY source-field pattern.
///
/// The reviewed x64 setup around lines 3211 and 3283 loads one scalar per
/// column from a source vector (`iStack_520` or `iStack_580`), multiplies it by
/// a closed literal (`0.25` or `0.5`), then calls `wrap_daxpy` on the current
/// source/destination vector descriptor. This helper ports that matrix-level
/// pattern as `target[:,j] += prefactor * column_scales[j] * source[:,j]`.
fn source_field_scaled_axis_daxpy(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    scales: ArrayView1<'_, Real>,
    prefactor: Real,
    axis: DaxpyScaleAxis,
    operation: &str,
) -> Result<()> {
    let axis_name = axis.name();
    let extent = axis.extent(source.nrows(), source.ncols());
    if target.dim() != source.dim() || scales.len() != extent {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock {operation} needs matching source/target matrices and one scale per {axis_name}, got target={:?} source={:?} scales={}",
            target.dim(),
            source.dim(),
            scales.len()
        )));
    }
    if !prefactor.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock {operation} needs finite prefactor, got {prefactor}"
        )));
    }

    let ndarray_axis = axis.ndarray_axis();
    for index in 0..extent {
        let scale = scales[index];
        if !scale.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock {operation} scale({index}) must be finite, got {scale}"
            )));
        }
        let alpha = prefactor * scale;
        if !alpha.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock {operation} alpha({index}) is invalid: {alpha}"
            )));
        }
        let current = target.index_axis(ndarray_axis, index).to_owned();
        let updated = gxtb_source_field_daxpy(
            source.index_axis(ndarray_axis, index),
            current.view(),
            alpha,
        )?;
        target.index_axis_mut(ndarray_axis, index).assign(&updated);
    }

    Ok(())
}

/// Apply the recovered `get_kfock` column-scaled DAXPY source-field pattern.
///
/// The reviewed x64 setup around lines 3211 and 3283 loads one scalar per
/// column from a source vector (`iStack_520` or `iStack_580`), multiplies it by
/// a closed literal (`0.25` or `0.5`), then calls `wrap_daxpy` on the current
/// source/destination vector descriptor. This helper ports that matrix-level
/// pattern as `target[:,j] += prefactor * column_scales[j] * source[:,j]`.
pub fn gxtb_source_field_scaled_column_daxpy(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    column_scales: ArrayView1<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    source_field_scaled_axis_daxpy(
        target,
        source,
        column_scales,
        prefactor,
        DaxpyScaleAxis::Column,
        "column-scaled daxpy",
    )
}

pub(crate) fn gxtb_kfock_add_row_scaled_overlap(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    row_scales: ArrayView1<'_, Real>,
    prefactor: Real,
) -> Result<()> {
    source_field_scaled_axis_daxpy(
        target,
        source,
        row_scales,
        prefactor,
        DaxpyScaleAxis::Row,
        "AO-cache row-scaled daxpy",
    )
}

/// Apply the two reviewed finite `get_kfock` DAXPY setup updates.
///
/// Line 3211 uses the `0.25` literal with scales loaded from `iStack_520`.
/// Line 3283 uses the `0.5` literal with scales loaded from `iStack_580`.
/// The descriptor-to-chemistry mapping is still explicit at the call site; this
/// helper only fixes the recovered source-field arithmetic.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_apply_released_daxpy_updates(
    target_025: &mut Array2<Real>,
    source_025: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
    target_05: &mut Array2<Real>,
    source_05: ArrayView2<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(
        target_025,
        source_025,
        onsite_fx_density_column_scales,
        0.25,
    )?;
    gxtb_source_field_scaled_column_daxpy(
        target_05,
        source_05,
        onsite_fx_density_overlap_diagonal_scales,
        0.5,
    )?;

    Ok(())
}

/// Apply the recovered x64 line-3211 DAXPY update from `var_4a0h`.
///
/// The finite `get_kfock` decompile loads one scale per column from
/// `iStack_520`, multiplies it by the literal `0.25`, and calls `wrap_daxpy`
/// with a `var_4a0h` source descriptor and `var_760h` destination column. This
/// wrapper names that exact recovered source-field update while leaving the
/// final BO/onsite-RI chemistry label explicit.
pub fn gxtb_kfock_add_symmetric_onsite_source(
    density_overlap_source_matrix: &mut Array2<Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_column_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(
        density_overlap_source_matrix,
        symmetric_source_matrix,
        onsite_fx_density_column_scales,
        0.25,
    )
}

/// Apply the recovered x64 line-3283 DAXPY update from `var_4a0h`.
///
/// After the late `var_4a0h` DSYMM/DGEMM segment, finite `get_kfock` builds an
/// `iStack_628` destination descriptor, loads one scale per column from
/// `iStack_580`, multiplies it by the literal `0.5`, and calls `wrap_daxpy`
/// with an `iStack_670` descriptor rooted at `var_4a0h`. The following
/// `iStack_5e0` scalar scatter remains a separate recovered operation.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update(
    half_daxpy_workspace: &mut Array2<Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
) -> Result<()> {
    gxtb_source_field_scaled_column_daxpy(
        half_daxpy_workspace,
        symmetric_source_matrix,
        onsite_fx_density_overlap_diagonal_scales,
        0.5,
    )
}

/// Apply the recovered line-3283 DAXPY and scalar scatter sequence.
///
/// The x64 branch first updates `iStack_628` from the `var_4a0h`-rooted
/// `iStack_670` descriptor with the `0.5 * iStack_580[j]` DAXPY scale, then
/// immediately performs the explicit-index `0.25 * iStack_5e0` scalar scatter
/// into the caller's target descriptor. Descriptor-index arithmetic remains
/// caller-owned until the surrounding `iStack_d0` layout is fully labeled.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_and_scatter(
    half_daxpy_workspace: &mut Array2<Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    onsite_fx_density_overlap_diagonal_scales: ArrayView1<'_, Real>,
    scatter_target: ArrayViewMut1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    target_indices: &[usize],
) -> Result<()> {
    gxtb_get_kfock_apply_symmetric_source_line3283_daxpy_update(
        half_daxpy_workspace,
        symmetric_source_matrix,
        onsite_fx_density_overlap_diagonal_scales,
    )?;
    gxtb_kfock_add_diagonal_scatter(scatter_target, onsite_fx_product_row_sum, target_indices)
}

/// Build the recovered `iStack_800` source vector from the current `var_4a8` column.
///
/// The finite x64 `get_kfock` branch stores `var_798h._4_4_` as a one-based
/// loop index, computes the descriptor base `(index - lower_bound) * stride`
/// at lines 1458 and 1470, copies that current `var_4a8` column into
/// `iStack_800` at lines 1487-1495 plus the scalar tail at lines 1510-1512,
/// and then passes `&iStack_800` to the line-1529 `onsite_fx_symv` call. This
/// helper ports only that clear producer. The later `iStack_860` and
/// `iStack_8c0` scratch producers remain explicit until their descriptor
/// lower-bound arithmetic is fully assigned.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_density_current_column_source(
    density_source_matrix: ArrayView2<'_, Real>,
    one_based_column: usize,
) -> Result<Array1<Real>> {
    if one_based_column == 0 || one_based_column > density_source_matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock var_4a8 current column index must be in 1..={}, got {one_based_column}",
            density_source_matrix.ncols()
        )));
    }

    let column = one_based_column - 1;
    let mut source = Array1::zeros(density_source_matrix.nrows());
    for row in 0..density_source_matrix.nrows() {
        let value = density_source_matrix[[row, column]];
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock var_4a8 current-column source ({row},{column}) must be finite, got {value}"
            )));
        }
        source[row] = value;
    }

    Ok(source)
}

/// Build the recovered `iStack_860` source vector from the `var_760` diagonal.
///
/// After the line-1529 `onsite_fx_symv` call, x64 `get_kfock` copies
/// `var_760` into `iStack_860` at lines 1543-1550 and 1564-1566 before the
/// line-1582 `onsite_fx_symv` call. The descriptor state is explicit in the
/// same function: `var_708 = 1`, `var_720 = 1`, row stride is `8`, and column
/// stride is `var_710`. Substituting those bounds into the recovered address
/// formula selects `var_760[k,k]`. This helper ports only that diagonal
/// producer; it does not assign the later BO/onsite-RI chemistry labels.
pub fn gxtb_get_kfock_density_overlap_diagonal_source(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    if density_overlap_source_matrix.nrows() != density_overlap_source_matrix.ncols() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock var_760 diagonal source needs a square matrix, got {:?}",
            density_overlap_source_matrix.dim()
        )));
    }

    let mut source = Array1::zeros(density_overlap_source_matrix.nrows());
    for index in 0..density_overlap_source_matrix.nrows() {
        let value = density_overlap_source_matrix[[index, index]];
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock var_760 diagonal source ({index},{index}) must be finite, got {value}"
            )));
        }
        source[index] = value;
    }

    Ok(source)
}

/// Build the recovered `iStack_8c0` source vector from `iStack_920` row sums.
///
/// The x64 finite `get_kfock` branch zeroes the temporary `puVar29` scratch
/// vector at lines 2274-2297, accumulates row pairs plus an optional tail from
/// `iStack_920` into it at lines 2324-2460, copies that vector to `iStack_8c0`
/// at lines 2474-2490, and passes `&iStack_8c0` to the line-2505
/// `onsite_fx_symv` call. The vectorized pair loop is a column-wise row
/// reduction, so this safe Rust helper exposes the semantic source as
/// `source[col] = sum_row iStack_920[row,col]`. The upstream construction of
/// `iStack_920` and final BO/onsite-RI labels remain caller-owned.
pub fn gxtb_get_kfock_product_row_sum_source(
    density_overlap_product: ArrayView2<'_, Real>,
) -> Result<Array1<Real>> {
    let mut source: Array1<Real> = Array1::zeros(density_overlap_product.ncols());
    for row in 0..density_overlap_product.nrows() {
        for column in 0..density_overlap_product.ncols() {
            let value = density_overlap_product[[row, column]];
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB get_kfock iStack_920 row-sum source ({row},{column}) must be finite, got {value}"
                )));
            }
            let updated = source[column] + value;
            if !updated.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB get_kfock iStack_920 row-sum source column {column} overflowed to {updated}"
                )));
            }
            source[column] = updated;
        }
    }

    Ok(source)
}

/// Paper-led SI Eq.156 source window feeding the recovered Eq.155/159 `get_gons` handoff.
///
/// The g-xTB SI defines the dual-density matrix as
/// `P_tilde = 0.5 * (P*S + S*P)`.  The released binary source setup preserves
/// the `P*S` orientation for the visible AO producer, then uses two AO-level
/// reductions that are equivalent to Eq.156 diagnostics for symmetric `P` and
/// `S`: the diagonal of `P*S`, and the column sums of `(P*S) ◦ S`.
///
/// The final `get_gons` charge source is shell-pair resolved.  For every atom
/// and every local target/source shell pair, this producer projects Eq.156 by
/// averaging the AO block of `P_tilde` over the target-shell degeneracy and the
/// source-shell degeneracy.  That projection is independent of chemical element
/// and therefore covers all `s`, `p`, `d`, and `f` shell topologies exposed by
/// the basis object.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOfxDualDensityChargeWindow {
    pub density_overlap: Array2<Real>,
    pub dual_density: Array2<Real>,
    pub dual_density_diagonal_source: Array1<Real>,
    pub overlap_weighted_density_overlap: Array2<Real>,
    pub overlap_weighted_column_sum_source: Array1<Real>,
    pub shell_pair_charge_window: Array3<Real>,
}

/// SI Eq.156 source-window differential with respect to an overlap-matrix perturbation.
///
/// Nuclear gradients in the g-xTB SI are written in Lagrangian form: at fixed
/// MO coefficients the electronic gradient is obtained by differentiating the
/// AO descriptors that depend explicitly on geometry.  For the recovered OFX
/// handoff the first geometry-sensitive descriptor is the overlap matrix in
/// Eq.156.  This type stores the exact first differential of every Eq.156 field
/// already used by the binary source setup.
#[derive(Debug, Clone, PartialEq)]
pub struct GxtbOfxDualDensityChargeWindowOverlapDerivative {
    pub density_overlap_derivative: Array2<Real>,
    pub dual_density_derivative: Array2<Real>,
    pub overlap_weighted_density_overlap_derivative: Array2<Real>,
    pub overlap_weighted_column_sum_source_derivative: Array1<Real>,
    pub shell_pair_charge_window_derivative: Array3<Real>,
}

/// q-vSZP chain-rule contribution to an AO overlap coordinate derivative.
///
/// Paper Eqs. 9-11 make each contracted q-vSZP AO depend linearly on an
/// effective atomic charge. At the descriptor level the resulting coordinate
/// derivative is
///
/// `dS_qvSZP = sum_A (partial S / partial q_eff_A) * d q_eff_A`.
#[derive(Debug, Clone, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbQvszpOverlapDerivativeDescriptor {
    pub effective_charge_derivative: Array1<Real>,
    pub overlap_derivative: Array2<Real>,
}

/// Spin-resolved SI Eq.156 descriptor producer for unrestricted α/β densities.
///
/// g-xTB open-shell calculations use separate α and β density matrices.  The
/// paper spin variables are total charge and magnetization, so this descriptor
/// keeps both representations available:
///
/// `P_charge = P_alpha + P_beta`, `P_magnet = P_alpha - P_beta`.
#[derive(Debug, Clone, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbOfxEq156SpinResolvedDualDensityChargeSourceWindows {
    pub alpha: GxtbOfxDualDensityChargeWindow,
    pub beta: GxtbOfxDualDensityChargeWindow,
    pub charge: GxtbOfxDualDensityChargeWindow,
    pub magnetization: GxtbOfxDualDensityChargeWindow,
}

/// Apply the q-vSZP effective-charge chain rule from paper Eqs. 9-11.
///
/// The caller supplies one AO-overlap Jacobian matrix per atom, i.e.
/// `overlap_effective_charge_jacobians[A,mu,nu] = partial S_mu,nu / partial q_eff_A`,
/// and the coordinate-direction derivative `d q_eff_A / dR`. The returned
/// `overlap_derivative` is the q-vSZP contribution that must be added to direct
/// AO overlap motion before SI Eq.153/156 coordinate-gradient assembly.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_qvszp_overlap_derivative_from_effective_charge_direction(
    basis: &BasisSet,
    overlap_effective_charge_jacobians: ArrayView3<'_, Real>,
    effective_charge_derivative: ArrayView1<'_, Real>,
) -> Result<GxtbQvszpOverlapDerivativeDescriptor> {
    let nat = basis.nsh_at.len();
    if effective_charge_derivative.len() != nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB q-vSZP overlap derivative needs one dq_eff/dR per atom, got {} for {nat} atoms",
            effective_charge_derivative.len()
        )));
    }
    if overlap_effective_charge_jacobians.dim() != (nat, basis.nao, basis.nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB q-vSZP overlap Jacobian shape {:?} does not match ({nat}, {}, {})",
            overlap_effective_charge_jacobians.dim(),
            basis.nao,
            basis.nao
        )));
    }

    let mut overlap_derivative = Array2::<Real>::zeros((basis.nao, basis.nao));
    for atom in 0..nat {
        let dq = effective_charge_derivative[atom];
        if !dq.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB q-vSZP effective-charge derivative atom {atom} must be finite, got {dq}"
            )));
        }
        for mu in 0..basis.nao {
            for nu in 0..basis.nao {
                let jacobian = overlap_effective_charge_jacobians[[atom, mu, nu]];
                if !jacobian.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB q-vSZP overlap Jacobian({atom},{mu},{nu}) must be finite, got {jacobian}"
                    )));
                }
                overlap_derivative[[mu, nu]] += jacobian * dq;
            }
        }
    }

    Ok(GxtbQvszpOverlapDerivativeDescriptor {
        effective_charge_derivative: effective_charge_derivative.to_owned(),
        overlap_derivative,
    })
}

fn validate_gxtb_ofx_density_overlap_inputs(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<()> {
    let expected = (basis.nao, basis.nao);
    if overlap.dim() != expected || density.dim() != expected {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.156 dual-density source needs square AO matrices {expected:?}, got overlap={:?} density={:?}",
            overlap.dim(),
            density.dim()
        )));
    }
    if basis.nsh != basis.iao_sh.len()
        || basis.nsh != basis.nao_sh.len()
        || basis.nsh != basis.sh2at.len()
    {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.156 dual-density source basis shell maps are inconsistent for {} shells",
            basis.nsh
        )));
    }
    if basis.ish_at.len() != basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.156 dual-density source atom-shell map lengths differ: ish_at={} nsh_at={}",
            basis.ish_at.len(),
            basis.nsh_at.len()
        )));
    }

    for ((row, col), &value) in overlap.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB SI Eq.156 overlap({row},{col}) must be finite, got {value}"
            )));
        }
    }
    for ((row, col), &value) in density.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB SI Eq.156 density({row},{col}) must be finite, got {value}"
            )));
        }
    }

    Ok(())
}

/// Build the universal SI Eq.156 AO and shell-pair source window for `get_gons`.
///
/// Returned fields intentionally keep both binary-visible AO reductions and the
/// paper-level shell-pair handoff:
///
/// - `density_overlap = P*S`;
/// - `dual_density = 0.5 * (P*S + S*P)`;
/// - `dual_density_diagonal_source[i] = (P*S)[i,i]`, equal to `P_tilde[i,i]`
///   for symmetric `P` and `S`;
/// - `overlap_weighted_column_sum_source[j] = sum_i ((P*S)[i,j] * S[i,j])`;
/// - `shell_pair_charge_window[t,s,A]` is the AO-block average
///   of `P_tilde` over target shell `t` and source shell `s` on atom `A`.
pub fn gxtb_ofx_dual_density_charge_source_window(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
) -> Result<GxtbOfxDualDensityChargeWindow> {
    validate_gxtb_ofx_density_overlap_inputs(basis, overlap, density)?;

    let density_overlap = density.dot(&overlap);
    let overlap_density = overlap.dot(&density);
    let mut dual_density = Array2::<Real>::zeros((basis.nao, basis.nao));
    for row in 0..basis.nao {
        for col in 0..basis.nao {
            let value = 0.5 * (density_overlap[[row, col]] + overlap_density[[row, col]]);
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB SI Eq.156 dual density ({row},{col}) is invalid: {value}"
                )));
            }
            dual_density[[row, col]] = value;
        }
    }

    let dual_density_diagonal_source =
        gxtb_get_kfock_density_overlap_diagonal_source(density_overlap.view())?;
    let overlap_weighted_density_overlap =
        gxtb_source_field_elementwise_product(density_overlap.view(), overlap)?;
    let overlap_weighted_column_sum_source =
        gxtb_get_kfock_product_row_sum_source(overlap_weighted_density_overlap.view())?;

    let nat = basis.nsh_at.len();
    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    if max_shells == 0 || nat == 0 {
        return Err(Error::InvalidInput(
            "g-xTB SI Eq.156 get_gons source window needs at least one atom-local shell"
                .to_string(),
        ));
    }

    let mut shell_pair_charge_window = Array3::<Real>::zeros((max_shells, max_shells, nat));
    for atom in 0..nat {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        for local_target in 0..nlocal {
            let target_shell = shell_start + local_target;
            let target_start = basis.iao_sh[target_shell];
            let target_count = basis.nao_sh[target_shell];
            if target_count == 0 {
                return Err(Error::InvalidInput(format!(
                    "g-xTB SI Eq.156 target shell {target_shell} on atom {atom} has zero AOs"
                )));
            }
            let target_end = target_start + target_count;
            for local_source in 0..nlocal {
                let source_shell = shell_start + local_source;
                let source_start = basis.iao_sh[source_shell];
                let source_count = basis.nao_sh[source_shell];
                if source_count == 0 {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB SI Eq.156 source shell {source_shell} on atom {atom} has zero AOs"
                    )));
                }
                let source_end = source_start + source_count;
                if target_end > basis.nao || source_end > basis.nao {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB SI Eq.156 shell-pair AO range target={target_start}..{target_end} source={source_start}..{source_end} exceeds nao={}",
                        basis.nao
                    )));
                }

                let mut block_sum = 0.0;
                for mu in target_start..target_end {
                    for nu in source_start..source_end {
                        let value = dual_density[[mu, nu]];
                        if !value.is_finite() {
                            return Err(Error::InvalidInput(format!(
                                "g-xTB SI Eq.156 dual-density AO block ({mu},{nu}) for shell pair ({local_target},{local_source},{atom}) must be finite, got {value}"
                            )));
                        }
                        block_sum += value;
                    }
                }
                let degeneracy = (target_count * source_count) as Real;
                let averaged = block_sum / degeneracy;
                if !averaged.is_finite() {
                    return Err(Error::Numerical(format!(
                        "g-xTB SI Eq.156 shell-pair source ({local_target},{local_source},{atom}) is invalid: {averaged}"
                    )));
                }
                shell_pair_charge_window[[local_target, local_source, atom]] = averaged;
            }
        }
    }

    Ok(GxtbOfxDualDensityChargeWindow {
        density_overlap,
        dual_density,
        dual_density_diagonal_source,
        overlap_weighted_density_overlap,
        overlap_weighted_column_sum_source,
        shell_pair_charge_window,
    })
}

/// Differentiate the universal SI Eq.156 source window with respect to `dS`.
///
/// For fixed density `P`, the recovered overlap-side descriptor differential is
///
/// `d(P*S) = P*dS`,
///
/// `d(P_tilde) = 0.5*(P*dS + dS*P)`,
///
/// `d((P*S) o S) = (P*dS) o S + (P*S) o dS`.
///
/// This is the gradient-side counterpart of
/// [`gxtb_ofx_dual_density_charge_source_window`].  It does not claim the
/// complete coordinate gradient; it supplies the descriptor derivative that is
/// contracted with the actual overlap derivatives in the SI Lagrangian
/// framework.
pub fn gxtb_ofx_dual_density_charge_source_window_overlap_derivative(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    density: ArrayView2<'_, Real>,
    overlap_derivative: ArrayView2<'_, Real>,
) -> Result<GxtbOfxDualDensityChargeWindowOverlapDerivative> {
    validate_gxtb_ofx_density_overlap_inputs(basis, overlap, density)?;
    if overlap_derivative.dim() != (basis.nao, basis.nao) {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.156 overlap derivative shape {:?} does not match AO shape ({}, {})",
            overlap_derivative.dim(),
            basis.nao,
            basis.nao
        )));
    }
    for ((row, col), &value) in overlap_derivative.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB SI Eq.156 overlap derivative ({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let density_overlap = density.dot(&overlap);
    let density_overlap_derivative = density.dot(&overlap_derivative);
    let overlap_density_derivative = overlap_derivative.dot(&density);

    let mut dual_density_derivative = Array2::<Real>::zeros((basis.nao, basis.nao));
    for row in 0..basis.nao {
        for col in 0..basis.nao {
            let value = 0.5
                * (density_overlap_derivative[[row, col]] + overlap_density_derivative[[row, col]]);
            if !value.is_finite() {
                return Err(Error::Numerical(format!(
                    "g-xTB SI Eq.156 dual-density derivative ({row},{col}) is invalid: {value}"
                )));
            }
            dual_density_derivative[[row, col]] = value;
        }
    }

    let first_weighted =
        gxtb_source_field_elementwise_product(density_overlap_derivative.view(), overlap)?;
    let second_weighted =
        gxtb_source_field_elementwise_product(density_overlap.view(), overlap_derivative)?;
    let overlap_weighted_density_overlap_derivative = &first_weighted + &second_weighted;
    let overlap_weighted_column_sum_source_derivative =
        gxtb_get_kfock_product_row_sum_source(overlap_weighted_density_overlap_derivative.view())?;

    let nat = basis.nsh_at.len();
    let max_shells = basis.nsh_at.iter().copied().max().unwrap_or(0);
    if max_shells == 0 || nat == 0 {
        return Err(Error::InvalidInput(
            "g-xTB SI Eq.156 derivative source window needs at least one atom-local shell"
                .to_string(),
        ));
    }

    let mut shell_pair_charge_window_derivative =
        Array3::<Real>::zeros((max_shells, max_shells, nat));
    for atom in 0..nat {
        let shell_start = basis.ish_at[atom];
        let nlocal = basis.nsh_at[atom];
        for local_target in 0..nlocal {
            let target_shell = shell_start + local_target;
            let target_start = basis.iao_sh[target_shell];
            let target_count = basis.nao_sh[target_shell];
            if target_count == 0 {
                return Err(Error::InvalidInput(format!(
                    "g-xTB SI Eq.156 derivative target shell {target_shell} on atom {atom} has zero AOs"
                )));
            }
            let target_end = target_start + target_count;
            for local_source in 0..nlocal {
                let source_shell = shell_start + local_source;
                let source_start = basis.iao_sh[source_shell];
                let source_count = basis.nao_sh[source_shell];
                if source_count == 0 {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB SI Eq.156 derivative source shell {source_shell} on atom {atom} has zero AOs"
                    )));
                }
                let source_end = source_start + source_count;
                if target_end > basis.nao || source_end > basis.nao {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB SI Eq.156 derivative shell-pair AO range target={target_start}..{target_end} source={source_start}..{source_end} exceeds nao={}",
                        basis.nao
                    )));
                }

                let mut block_sum = 0.0;
                for mu in target_start..target_end {
                    for nu in source_start..source_end {
                        block_sum += dual_density_derivative[[mu, nu]];
                    }
                }
                let averaged = block_sum / (target_count * source_count) as Real;
                if !averaged.is_finite() {
                    return Err(Error::Numerical(format!(
                        "g-xTB SI Eq.156 derivative shell-pair source ({local_target},{local_source},{atom}) is invalid: {averaged}"
                    )));
                }
                shell_pair_charge_window_derivative[[local_target, local_source, atom]] = averaged;
            }
        }
    }

    Ok(GxtbOfxDualDensityChargeWindowOverlapDerivative {
        density_overlap_derivative,
        dual_density_derivative,
        overlap_weighted_density_overlap_derivative,
        overlap_weighted_column_sum_source_derivative,
        shell_pair_charge_window_derivative,
    })
}

/// Build unrestricted α/β SI Eq.156 source windows and their charge/magnetization sums.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_ofx_eq156_spin_resolved_dual_density_charge_source_windows(
    basis: &BasisSet,
    overlap: ArrayView2<'_, Real>,
    alpha_density: ArrayView2<'_, Real>,
    beta_density: ArrayView2<'_, Real>,
) -> Result<GxtbOfxEq156SpinResolvedDualDensityChargeSourceWindows> {
    if alpha_density.dim() != beta_density.dim() {
        return Err(Error::InvalidInput(format!(
            "g-xTB SI Eq.156 spin-resolved alpha/beta density shapes differ: {:?} vs {:?}",
            alpha_density.dim(),
            beta_density.dim()
        )));
    }

    let alpha = gxtb_ofx_dual_density_charge_source_window(basis, overlap, alpha_density)?;
    let beta = gxtb_ofx_dual_density_charge_source_window(basis, overlap, beta_density)?;
    let charge_density = &alpha_density + &beta_density;
    let magnetization_density = &alpha_density - &beta_density;
    let charge = gxtb_ofx_dual_density_charge_source_window(basis, overlap, charge_density.view())?;
    let magnetization =
        gxtb_ofx_dual_density_charge_source_window(basis, overlap, magnetization_density.view())?;

    Ok(GxtbOfxEq156SpinResolvedDualDensityChargeSourceWindows {
        alpha,
        beta,
        charge,
        magnetization,
    })
}

/// Live SI Eq.155/159 one-center tensor recovered from Eq.156 `onsite_fx_symv` samples.
///
/// This is the next binary handoff after the universal Eq.156 source producer.
/// The finite `get_kfock` setup first materializes Eq.156 AO source vectors
/// such as `diag(P*S)` and `colsum((P*S) o S)`, then applies the live `get_gons`
/// one-center tensor through `onsite_fx_symv`.  For one current atom, each
/// sample obeys the shell-sum equation
///
/// `target_mean[target_shell] = sum_source Lambda_live[target, source, atom]
///                              * sum_AO(source_vector[source_shell])`.
///
/// This type keeps the solved tensor and two diagnostics: the residual of the
/// recovered shell linear systems, and the largest within-shell spread seen in
/// target AO values before averaging.
#[derive(Debug, Clone, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbOfxEq156Eq155SymvOnecenterTensor {
    pub onecenter_shell_tensor: Array3<Real>,
    pub max_abs_residual: Real,
    pub max_target_shell_spread: Real,
}

#[cfg(feature = "gxtb-audit")]
fn gxtb_solve_dense_linear_system(
    matrix: Array2<Real>,
    rhs: Array1<Real>,
    context: &str,
) -> Result<Array1<Real>> {
    let n = rhs.len();
    if matrix.dim() != (n, n) {
        return Err(Error::InvalidInput(format!(
            "{context} linear solve needs a square {n}x{n} matrix, got {:?}",
            matrix.dim()
        )));
    }
    for ((row, col), &value) in matrix.indexed_iter() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{context} linear solve matrix({row},{col}) must be finite, got {value}"
            )));
        }
    }
    for (row, &value) in rhs.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "{context} linear solve rhs({row}) must be finite, got {value}"
            )));
        }
    }

    let pivot_floor = 1.0e-18;
    let (factors, pivots) = crate::lapack::getrf(&matrix).map_err(|err| {
        Error::Numerical(format!("{context} linear solve is rank deficient: {err}"))
    })?;
    for pivot in 0..n {
        let pivot_abs = factors[[pivot, pivot]].abs();
        if pivot_abs <= pivot_floor {
            return Err(Error::Numerical(format!(
                "{context} linear solve is rank deficient at pivot {pivot}; max pivot {pivot_abs}"
            )));
        }
    }
    let pivots = Array1::from_vec(pivots);
    let rhs_col = Array2::from_shape_fn((n, 1), |(row, _)| rhs[row]);
    let solution = crate::lapack::getrs(&factors, &rhs_col, &pivots)
        .map_err(|err| Error::Numerical(format!("{context} linear solve failed: {err}")))?
        .column(0)
        .to_owned();
    for (row, &value) in solution.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::Numerical(format!(
                "{context} linear solve solution({row}) is invalid: {value}"
            )));
        }
    }

    Ok(solution)
}

/// Solve the live Eq.155/159 `get_gons` tensor from Eq.156 onsite-FX symv samples.
///
/// The solver is element-agnostic and shell-topology agnostic.  It uses only the
/// `BasisSet` shell/AO maps, so `s`, `p`, `d`, and `f` shells are handled by the
/// same shell-sum equations.  The caller must provide at least as many linearly
/// independent samples as the number of local shells on `current_atom`; otherwise
/// the normal equations are singular and the function rejects the handoff.
///
/// This function is a binary recovery boundary, not a table retune: it recovers
/// the live one-center tensor that already includes the SI Eq.155 `Lambda0`,
/// exchange fraction `alpha`, and the late `get_gons` charge/source transform.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_ofx_eq156_eq155_onecenter_tensor_from_onsite_fx_symv_samples(
    basis: &BasisSet,
    current_atom: usize,
    source_samples: &[ArrayView1<'_, Real>],
    target_samples: &[ArrayView1<'_, Real>],
) -> Result<GxtbOfxEq156Eq155SymvOnecenterTensor> {
    let (max_shells, nat) =
        validate_gxtb_fock_atom_shell_basis(basis, "Eq.156/Eq.155 onsite-FX symv inversion")?;
    if current_atom >= nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.156/Eq.155 onsite-FX symv inversion current atom {current_atom} is outside {nat} atoms"
        )));
    }
    if source_samples.len() != target_samples.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.156/Eq.155 onsite-FX symv inversion got {} source samples and {} target samples",
            source_samples.len(),
            target_samples.len()
        )));
    }

    let nlocal = basis.nsh_at[current_atom];
    if nlocal == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.156/Eq.155 onsite-FX symv inversion current atom {current_atom} has no local shells"
        )));
    }
    if source_samples.len() < nlocal {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.156/Eq.155 onsite-FX symv inversion needs at least {nlocal} independent samples for atom {current_atom}, got {}",
            source_samples.len()
        )));
    }

    let nsamples = source_samples.len();
    let mut shell_source_sums = Array2::<Real>::zeros((nsamples, nlocal));
    for (sample, source) in source_samples.iter().enumerate() {
        if source.len() != basis.nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB Eq.156/Eq.155 onsite-FX symv inversion source sample {sample} has length {}, expected {}",
                source.len(),
                basis.nao
            )));
        }
        for (ao, &value) in source.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB Eq.156/Eq.155 onsite-FX symv inversion source sample {sample} AO {ao} must be finite, got {value}"
                )));
            }
        }

        for local_source in 0..nlocal {
            let source_shell = basis.ish_at[current_atom] + local_source;
            let start = basis.iao_sh[source_shell];
            let end = start + basis.nao_sh[source_shell];
            if end > basis.nao {
                return Err(Error::InvalidInput(format!(
                    "g-xTB Eq.156/Eq.155 onsite-FX symv inversion source shell {source_shell} range {start}..{end} exceeds nao={}",
                    basis.nao
                )));
            }
            shell_source_sums[[sample, local_source]] =
                source.slice(s![start..end]).iter().copied().sum::<Real>();
        }
    }

    let mut normal_matrix = Array2::<Real>::zeros((nlocal, nlocal));
    for lhs in 0..nlocal {
        for rhs in 0..nlocal {
            let mut value = 0.0;
            for sample in 0..nsamples {
                value += shell_source_sums[[sample, lhs]] * shell_source_sums[[sample, rhs]];
            }
            normal_matrix[[lhs, rhs]] = value;
        }
    }

    let mut onecenter_shell_tensor = Array3::<Real>::zeros((max_shells, max_shells, nat));
    let mut target_shell_means = Array2::<Real>::zeros((nsamples, nlocal));
    let mut max_target_shell_spread: Real = 0.0;

    for (sample, target) in target_samples.iter().enumerate() {
        if target.len() != basis.nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB Eq.156/Eq.155 onsite-FX symv inversion target sample {sample} has length {}, expected {}",
                target.len(),
                basis.nao
            )));
        }
        for (ao, &value) in target.iter().enumerate() {
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB Eq.156/Eq.155 onsite-FX symv inversion target sample {sample} AO {ao} must be finite, got {value}"
                )));
            }
        }

        for local_target in 0..nlocal {
            let target_shell = basis.ish_at[current_atom] + local_target;
            let start = basis.iao_sh[target_shell];
            let end = start + basis.nao_sh[target_shell];
            if end > basis.nao || start == end {
                return Err(Error::InvalidInput(format!(
                    "g-xTB Eq.156/Eq.155 onsite-FX symv inversion target shell {target_shell} range {start}..{end} is invalid for nao={}",
                    basis.nao
                )));
            }
            let mut sum = 0.0;
            let mut min_value = Real::INFINITY;
            let mut max_value = Real::NEG_INFINITY;
            for ao in start..end {
                let value = target[ao];
                sum += value;
                min_value = min_value.min(value);
                max_value = max_value.max(value);
            }
            target_shell_means[[sample, local_target]] = sum / (end - start) as Real;
            max_target_shell_spread = max_target_shell_spread.max(max_value - min_value);
        }
    }

    for local_target in 0..nlocal {
        let mut normal_rhs = Array1::<Real>::zeros(nlocal);
        for local_source in 0..nlocal {
            let mut value = 0.0;
            for sample in 0..nsamples {
                value += shell_source_sums[[sample, local_source]]
                    * target_shell_means[[sample, local_target]];
            }
            normal_rhs[local_source] = value;
        }

        let solution = gxtb_solve_dense_linear_system(
            normal_matrix.clone(),
            normal_rhs,
            &format!(
                "g-xTB Eq.156/Eq.155 onsite-FX symv inversion atom {current_atom} target shell {local_target}"
            ),
        )?;
        for local_source in 0..nlocal {
            onecenter_shell_tensor[[local_target, local_source, current_atom]] =
                solution[local_source];
        }
    }

    let mut max_abs_residual: Real = 0.0;
    for sample in 0..nsamples {
        for local_target in 0..nlocal {
            let mut predicted = 0.0;
            for local_source in 0..nlocal {
                predicted += onecenter_shell_tensor[[local_target, local_source, current_atom]]
                    * shell_source_sums[[sample, local_source]];
            }
            max_abs_residual = max_abs_residual
                .max((predicted - target_shell_means[[sample, local_target]]).abs());
        }
    }

    Ok(GxtbOfxEq156Eq155SymvOnecenterTensor {
        onecenter_shell_tensor,
        max_abs_residual,
        max_target_shell_spread,
    })
}

/// Recover a closed-shell Eq.155/159 tensor from symv samples plus the direct SI Eq.155 `s-*` row.
///
/// UO2Cl2 exposes a final central-U `onsite_fx_symv` sample matrix with rank
/// three for four local shells. The released-binary call also carries `stack1`,
/// which is the direct one-center shell-class descriptor row
/// `[s-s, s-p, s-d, s-f]`. The SI Eq.155 one-center tensor is symmetric for the
/// closed-shell shell-class panel, so this direct row provides the missing rank
/// constraint without inventing an element-pair rule.
///
/// The solver sets `X[0,s]=X[s,0]=direct_s_row[s]`, then solves the remaining
/// `p/d/f` block from the observed `onsite_fx_symv` targets.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_ofx_eq155_eq159_onecenter_tensor_from_direct_s_row_and_symv_samples(
    basis: &BasisSet,
    current_atom: usize,
    direct_s_row: ArrayView1<'_, Real>,
    source_samples: &[ArrayView1<'_, Real>],
    target_samples: &[ArrayView1<'_, Real>],
) -> Result<GxtbOfxEq156Eq155SymvOnecenterTensor> {
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(
        basis,
        "Eq.155/Eq.159 direct s-row constrained onsite-FX symv inversion",
    )?;
    if current_atom >= nat {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.155/Eq.159 direct s-row inversion current atom {current_atom} is outside {nat} atoms"
        )));
    }
    if source_samples.len() != target_samples.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.155/Eq.159 direct s-row inversion got {} source samples and {} target samples",
            source_samples.len(),
            target_samples.len()
        )));
    }

    let nlocal = basis.nsh_at[current_atom];
    if nlocal == 0 {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.155/Eq.159 direct s-row inversion current atom {current_atom} has no local shells"
        )));
    }
    if direct_s_row.len() != nlocal {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.155/Eq.159 direct s-row descriptor length {} does not match atom {current_atom} local shell count {nlocal}",
            direct_s_row.len()
        )));
    }
    for (slot, &value) in direct_s_row.iter().enumerate() {
        if !value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB Eq.155/Eq.159 direct s-row descriptor slot {slot} must be finite, got {value}"
            )));
        }
    }
    if nlocal == 1 {
        let mut tensor = Array3::<Real>::zeros((max_shells, max_shells, nat));
        tensor[[0, 0, current_atom]] = direct_s_row[0];
        return Ok(GxtbOfxEq156Eq155SymvOnecenterTensor {
            onecenter_shell_tensor: tensor,
            max_abs_residual: 0.0,
            max_target_shell_spread: 0.0,
        });
    }
    if source_samples.len() < nlocal - 1 {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.155/Eq.159 direct s-row inversion needs at least {} samples for the reduced shell block, got {}",
            nlocal - 1,
            source_samples.len()
        )));
    }

    let nsamples = source_samples.len();
    let mut shell_source_sums = Array2::<Real>::zeros((nsamples, nlocal));
    for (sample, source) in source_samples.iter().enumerate() {
        if source.len() != basis.nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB Eq.155/Eq.159 direct s-row inversion source sample {sample} has length {}, expected {}",
                source.len(),
                basis.nao
            )));
        }
        for local_source in 0..nlocal {
            let source_shell = basis.ish_at[current_atom] + local_source;
            let start = basis.iao_sh[source_shell];
            let end = start + basis.nao_sh[source_shell];
            let mut sum = 0.0;
            for ao in start..end {
                let value = source[ao];
                if !value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB Eq.155/Eq.159 direct s-row inversion source sample {sample} AO {ao} must be finite, got {value}"
                    )));
                }
                sum += value;
            }
            shell_source_sums[[sample, local_source]] = sum;
        }
    }

    let mut target_shell_means = Array2::<Real>::zeros((nsamples, nlocal));
    let mut max_target_shell_spread: Real = 0.0;
    for (sample, target) in target_samples.iter().enumerate() {
        if target.len() != basis.nao {
            return Err(Error::InvalidInput(format!(
                "g-xTB Eq.155/Eq.159 direct s-row inversion target sample {sample} has length {}, expected {}",
                target.len(),
                basis.nao
            )));
        }
        for local_target in 0..nlocal {
            let target_shell = basis.ish_at[current_atom] + local_target;
            let start = basis.iao_sh[target_shell];
            let end = start + basis.nao_sh[target_shell];
            let mut sum = 0.0;
            let mut min_value = Real::INFINITY;
            let mut max_value = Real::NEG_INFINITY;
            for ao in start..end {
                let value = target[ao];
                if !value.is_finite() {
                    return Err(Error::InvalidInput(format!(
                        "g-xTB Eq.155/Eq.159 direct s-row inversion target sample {sample} AO {ao} must be finite, got {value}"
                    )));
                }
                sum += value;
                min_value = min_value.min(value);
                max_value = max_value.max(value);
            }
            target_shell_means[[sample, local_target]] = sum / (end - start) as Real;
            max_target_shell_spread = max_target_shell_spread.max(max_value - min_value);
        }
    }

    let reduced = nlocal - 1;
    let mut reduced_normal_matrix = Array2::<Real>::zeros((reduced, reduced));
    for lhs in 0..reduced {
        for rhs in 0..reduced {
            let mut value = 0.0;
            for sample in 0..nsamples {
                value +=
                    shell_source_sums[[sample, lhs + 1]] * shell_source_sums[[sample, rhs + 1]];
            }
            reduced_normal_matrix[[lhs, rhs]] = value;
        }
    }

    let mut onecenter_shell_tensor = Array3::<Real>::zeros((max_shells, max_shells, nat));
    for local_shell in 0..nlocal {
        onecenter_shell_tensor[[0, local_shell, current_atom]] = direct_s_row[local_shell];
        onecenter_shell_tensor[[local_shell, 0, current_atom]] = direct_s_row[local_shell];
    }

    for local_target in 1..nlocal {
        let mut reduced_rhs = Array1::<Real>::zeros(reduced);
        for local_source in 1..nlocal {
            let mut value = 0.0;
            for sample in 0..nsamples {
                let known_s_row_contribution =
                    direct_s_row[local_target] * shell_source_sums[[sample, 0]];
                value += shell_source_sums[[sample, local_source]]
                    * (target_shell_means[[sample, local_target]] - known_s_row_contribution);
            }
            reduced_rhs[local_source - 1] = value;
        }

        let solution = gxtb_solve_dense_linear_system(
            reduced_normal_matrix.clone(),
            reduced_rhs,
            &format!(
                "g-xTB Eq.155/Eq.159 direct s-row inversion atom {current_atom} target shell {local_target}"
            ),
        )?;
        for local_source in 1..nlocal {
            onecenter_shell_tensor[[local_target, local_source, current_atom]] =
                solution[local_source - 1];
        }
    }

    let mut max_abs_residual: Real = 0.0;
    for sample in 0..nsamples {
        for local_target in 0..nlocal {
            let mut predicted = 0.0;
            for local_source in 0..nlocal {
                predicted += onecenter_shell_tensor[[local_target, local_source, current_atom]]
                    * shell_source_sums[[sample, local_source]];
            }
            max_abs_residual = max_abs_residual
                .max((predicted - target_shell_means[[sample, local_target]]).abs());
        }
    }

    Ok(GxtbOfxEq156Eq155SymvOnecenterTensor {
        onecenter_shell_tensor,
        max_abs_residual,
        max_target_shell_spread,
    })
}

/// Owned sample block for one atom-local SI Eq.156 -> Eq.155/159 `onsite_fx_symv` solve.
///
/// Each source sample is an AO vector produced by the SI Eq.156 source stage
/// (`diag(P*S)`, `colsum((P*S) o S)`, or an equivalent independent source).
/// Each target sample is the AO vector observed after applying the live
/// one-center onsite-FX descriptor for the same atom.  Keeping the samples
/// owned makes this type usable in fixture records and synthetic all-element
/// tracklist tests without lifetime plumbing.
#[derive(Debug, Clone, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbOfxEq156Eq155SymvAtomSampleSet {
    pub current_atom: usize,
    pub source_samples: Vec<Array1<Real>>,
    pub target_samples: Vec<Array1<Real>>,
}

/// Molecule-level live SI Eq.155/159 one-center tensor recovered from atom sample sets.
#[derive(Debug, Clone, PartialEq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbOfxEq156Eq155SymvMoleculeOnecenterTensor {
    pub onecenter_shell_tensor: Array3<Real>,
    pub recovered_atoms: Vec<usize>,
    pub max_abs_residual: Real,
    pub max_target_shell_spread: Real,
}

/// Recover the molecule-level live Eq.155/159 tensor from atom-local symv sample sets.
///
/// This is the default late descriptor recovery surface above `get_gons`: for
/// every supplied atom, the function solves the local shell-pair descriptor
/// `X[t,s,A]` from the SI Eq.156 source samples and the observed
/// `onsite_fx_symv` targets.  Missing atoms are left as zero so fixture-limited
/// captures can be represented honestly; production promotion must use a
/// complete sample set and test it explicitly.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_ofx_eq156_eq155_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
    basis: &BasisSet,
    atom_sample_sets: &[GxtbOfxEq156Eq155SymvAtomSampleSet],
) -> Result<GxtbOfxEq156Eq155SymvMoleculeOnecenterTensor> {
    let (max_shells, nat) = validate_gxtb_fock_atom_shell_basis(
        basis,
        "Eq.156/Eq.155 molecule-level onsite-FX symv inversion",
    )?;
    if atom_sample_sets.is_empty() {
        return Err(Error::InvalidInput(
            "g-xTB Eq.156/Eq.155 molecule-level onsite-FX symv inversion needs at least one atom sample set"
                .to_string(),
        ));
    }

    let mut seen_atoms = vec![false; nat];
    let mut recovered_atoms = Vec::<usize>::new();
    let mut onecenter_shell_tensor = Array3::<Real>::zeros((max_shells, max_shells, nat));
    let mut max_abs_residual: Real = 0.0;
    let mut max_target_shell_spread: Real = 0.0;

    for sample_set in atom_sample_sets {
        let current_atom = sample_set.current_atom;
        if current_atom >= nat {
            return Err(Error::InvalidInput(format!(
                "g-xTB Eq.156/Eq.155 molecule-level onsite-FX symv inversion atom {current_atom} is outside {nat} atoms"
            )));
        }
        if seen_atoms[current_atom] {
            return Err(Error::InvalidInput(format!(
                "g-xTB Eq.156/Eq.155 molecule-level onsite-FX symv inversion got duplicate sample set for atom {current_atom}"
            )));
        }
        if sample_set.source_samples.len() != sample_set.target_samples.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB Eq.156/Eq.155 molecule-level onsite-FX symv inversion atom {current_atom} got {} source samples and {} target samples",
                sample_set.source_samples.len(),
                sample_set.target_samples.len()
            )));
        }

        let source_views = sample_set
            .source_samples
            .iter()
            .map(|sample| sample.view())
            .collect::<Vec<_>>();
        let target_views = sample_set
            .target_samples
            .iter()
            .map(|sample| sample.view())
            .collect::<Vec<_>>();
        let assembled_result = gxtb_ofx_eq156_eq155_onecenter_tensor_from_onsite_fx_symv_samples(
            basis,
            current_atom,
            &source_views,
            &target_views,
        )?;

        for local_target in 0..basis.nsh_at[current_atom] {
            for local_source in 0..basis.nsh_at[current_atom] {
                onecenter_shell_tensor[[local_target, local_source, current_atom]] =
                    assembled_result.onecenter_shell_tensor
                        [[local_target, local_source, current_atom]];
            }
        }
        max_abs_residual = max_abs_residual.max(assembled_result.max_abs_residual);
        max_target_shell_spread =
            max_target_shell_spread.max(assembled_result.max_target_shell_spread);
        seen_atoms[current_atom] = true;
        recovered_atoms.push(current_atom);
    }

    Ok(GxtbOfxEq156Eq155SymvMoleculeOnecenterTensor {
        onecenter_shell_tensor,
        recovered_atoms,
        max_abs_residual,
        max_target_shell_spread,
    })
}

/// Recover the molecule-level live Eq.155/159 tensor and require every atom to be covered.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_ofx_eq156_eq155_complete_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
    basis: &BasisSet,
    atom_sample_sets: &[GxtbOfxEq156Eq155SymvAtomSampleSet],
) -> Result<GxtbOfxEq156Eq155SymvMoleculeOnecenterTensor> {
    let assembled_result =
        gxtb_ofx_eq156_eq155_molecular_onecenter_tensor_from_onsite_fx_symv_sample_sets(
            basis,
            atom_sample_sets,
        )?;
    if assembled_result.recovered_atoms.len() != basis.nsh_at.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB Eq.156/Eq.155 complete molecule-level onsite-FX symv inversion recovered {} atoms but basis has {} atoms",
            assembled_result.recovered_atoms.len(),
            basis.nsh_at.len()
        )));
    }
    Ok(assembled_result)
}

/// Apply the recovered x64 `get_kfock` line-3283 scalar scatter update.
///
/// Immediately after the second recovered DAXPY loop, the decompile loads one
/// scalar from `iStack_5e0`, loads an existing target scalar through the
/// descriptor-index arithmetic around `iStack_d0`, and stores
/// `old + 0.25 * iStack_5e0[k]` using `vfmadd213sd`. The descriptor arithmetic
/// is still caller-owned; this helper ports only the safe explicit-index
/// scatter-add and keeps the recovered `0.25` literal named.
pub fn gxtb_kfock_add_diagonal_scatter(
    mut target: ArrayViewMut1<'_, Real>,
    onsite_fx_product_row_sum: ArrayView1<'_, Real>,
    target_indices: &[usize],
) -> Result<()> {
    if onsite_fx_product_row_sum.len() != target_indices.len() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock line-3283 scatter add needs one target index per iStack_5e0 scalar, got {} values and {} indices",
            onsite_fx_product_row_sum.len(),
            target_indices.len()
        )));
    }

    for (slot, (&source_value, &target_index)) in onsite_fx_product_row_sum
        .iter()
        .zip(target_indices.iter())
        .enumerate()
    {
        if target_index >= target.len() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 scatter target index {target_index} for slot {slot} is out of bounds for length {}",
                target.len()
            )));
        }
        if !source_value.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 iStack_5e0 scalar {slot} must be finite, got {source_value}"
            )));
        }
        let previous = target[target_index];
        if !previous.is_finite() {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3283 target scalar {target_index} must start finite, got {previous}"
            )));
        }
        let updated = source_value.mul_add(GXTB_KFOCK_DIAGONAL_SCATTER_PREFACTOR, previous);
        if !updated.is_finite() {
            return Err(Error::Numerical(format!(
                "g-xTB get_kfock line-3283 scatter result for slot {slot} is invalid: {updated}"
            )));
        }
        target[target_index] = updated;
    }

    Ok(())
}

/// Descriptor fields for the recovered x64 `get_kfock` line-3297 scatter index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(feature = "gxtb-audit")]
pub struct GxtbKfockLine3297ScatterIndexInput {
    /// Length of the flattened target buffer addressed by the recovered store.
    pub target_len: usize,
    /// Number of loop slots to translate into target indices.
    pub slot_count: usize,
    /// Outer descriptor index loaded as `var_798h._4_4_`.
    pub outer_index: isize,
    /// Outer descriptor lower bound loaded from `iStack_d0 + 0x420`.
    pub outer_lower_bound: isize,
    /// Element-normalized outer stride corresponding to `iStack_d0 + 0x418`.
    pub outer_stride: isize,
    /// Column descriptor lower bound loaded from `iStack_d0 + 0x408`.
    pub column_lower_bound: isize,
    /// Element-normalized column stride corresponding to `iStack_d0 + 0x400`.
    pub column_stride: isize,
    /// Diagonal descriptor lower bound loaded from `iStack_d0 + 0x3f0`.
    pub diagonal_lower_bound: isize,
}

/// Translate the recovered x64 line-3297 scatter descriptor arithmetic.
///
/// Lines 3286-3297 compute `iVar46` from the current loop slot, increment the
/// loop slot for the column descriptor, then read/write
/// `base + byte_outer_stride*(outer-lower) + byte_column_stride*(slot+1-lower)
/// + 8 + 8*(slot-diagonal_lower)`. This helper takes the two byte strides after
/// division by `sizeof(Real)` and returns element indices relative to the target
/// base so the caller can feed them to
/// [`gxtb_kfock_add_diagonal_scatter`].
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_line_3297_scatter_indices(
    input: GxtbKfockLine3297ScatterIndexInput,
) -> Result<Vec<usize>> {
    let outer_delta = input
        .outer_index
        .checked_sub(input.outer_lower_bound)
        .ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 outer index overflow: {} - {}",
                input.outer_index, input.outer_lower_bound
            ))
        })?;
    let outer_offset = outer_delta.checked_mul(input.outer_stride).ok_or_else(|| {
        Error::InvalidInput(format!(
            "g-xTB get_kfock line-3297 outer offset overflow: {outer_delta} * {}",
            input.outer_stride
        ))
    })?;

    let mut indices = Vec::with_capacity(input.slot_count);
    for slot in 0..input.slot_count {
        let slot_index = isize::try_from(slot).map_err(|_| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 slot {slot} exceeds isize range"
            ))
        })?;
        let incremented_slot = slot_index.checked_add(1).ok_or_else(|| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 incremented slot overflows for slot {slot}"
            ))
        })?;
        let column_delta = incremented_slot
            .checked_sub(input.column_lower_bound)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 column index overflow: {incremented_slot} - {}",
                    input.column_lower_bound
                ))
            })?;
        let column_offset = column_delta
            .checked_mul(input.column_stride)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 column offset overflow: {column_delta} * {}",
                    input.column_stride
                ))
            })?;
        let diagonal_offset = slot_index
            .checked_sub(input.diagonal_lower_bound)
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 diagonal index overflow: {slot_index} - {}",
                    input.diagonal_lower_bound
                ))
            })?;
        let descriptor_index = outer_offset
            .checked_add(column_offset)
            .and_then(|value| value.checked_add(1))
            .and_then(|value| value.checked_add(diagonal_offset))
            .ok_or_else(|| {
                Error::InvalidInput(format!(
                    "g-xTB get_kfock line-3297 target index overflow for slot {slot}"
                ))
            })?;
        if descriptor_index < 0 {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {descriptor_index} for slot {slot} is negative"
            )));
        }
        let target_index = usize::try_from(descriptor_index).map_err(|_| {
            Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {descriptor_index} for slot {slot} exceeds usize range"
            ))
        })?;
        if target_index >= input.target_len {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock line-3297 target index {target_index} for slot {slot} is out of bounds for length {}",
                input.target_len
            )));
        }
        indices.push(target_index);
    }

    Ok(indices)
}

/// Apply the decompiled `onsite_fx_symv` source setup to every matrix column.
///
/// The x64 `get_kfock` source setup copies current AO slices into temporary
/// descriptors such as `iStack_800`, `iStack_860`, and `iStack_8c0`, calls the
/// recovered `onsite_fx_symv` worker, then stores the output vectors in sibling
/// descriptors (`iStack_520`, `iStack_580`, `iStack_5e0`). This helper is the
/// safe matrix-level adapter around the already-ported vector worker.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_source_field_onsite_fx_symv_columns(
    target: &mut Array2<Real>,
    source: ArrayView2<'_, Real>,
    basis: &BasisSet,
    tensor: ArrayView4<'_, Real>,
) -> Result<()> {
    if target.dim() != source.dim() || source.nrows() != basis.nao {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock onsite-FX source setup needs source/target matrices with {} AO rows and matching shape, got target={:?} source={:?}",
            basis.nao,
            target.dim(),
            source.dim()
        )));
    }

    for column in 0..source.ncols() {
        let source_column = source.column(column).to_vec();
        let mut target_column = target.column(column).to_vec();
        gxtb_onsite_fx_tensor_symv(&mut target_column, &source_column, basis, tensor)?;
        for (row, value) in target_column.into_iter().enumerate() {
            target[[row, column]] = value;
        }
    }

    Ok(())
}

/// Matrix transpose selector matching `ref/tblite` `wrap_dgemm` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldTranspose {
    None,
    #[cfg(feature = "gxtb-audit")]
    Transpose,
}

/// Symmetric-matrix side selector matching BLAS `dsymm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldSymmSide {
    Left,
    #[cfg(feature = "gxtb-audit")]
    Right,
}

/// Symmetric-matrix storage selector matching BLAS `uplo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GxtbSourceFieldTriangle {
    Upper,
    #[cfg(feature = "gxtb-audit")]
    Lower,
}

/// Safe Rust source-field port of `ref/tblite` `wrap_dgemm`.
///
/// The open wrapper defaults to `transa='n'`, `transb='n'`, `alpha=1`, and
/// `beta=0`, then calls BLAS `dgemm` as `C = alpha * op(A) * op(B) + beta * C`.
/// The closed g-xTB `get_kfock` source setup calls the same wrapper before
/// later Hadamard helpers, so this routine keeps a source-field equivalent in
/// production Rust without using external LAPACK/BLAS.
pub fn gxtb_source_field_dgemm(
    amat: ArrayView2<'_, Real>,
    bmat: ArrayView2<'_, Real>,
    cmat: ArrayView2<'_, Real>,
    transa: GxtbSourceFieldTranspose,
    transb: GxtbSourceFieldTranspose,
    alpha: Real,
    beta: Real,
) -> Result<Array2<Real>> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dgemm needs finite alpha/beta, got alpha={alpha} beta={beta}"
        )));
    }
    let (m, k_a) = source_field_op_shape(amat, transa);
    let (k_b, n) = source_field_op_shape(bmat, transb);
    if k_a != k_b || cmat.dim() != (m, n) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dgemm shape mismatch: op(A)=({m}, {k_a}), op(B)=({k_b}, {n}), C={:?}",
            cmat.dim()
        )));
    }

    for (label, matrix) in [("A", amat), ("B", bmat), ("C", cmat)] {
        if let Some(((row, col), &value)) =
            matrix.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field dgemm {label}({row},{col}) must be finite, got {value}"
            )));
        }
    }

    // Named released-binary boundary: `wrap_dgemm` lowers this stage to a
    // level-3 BLAS call.  Keep the same staged matrix operation on the pure
    // Rust backend instead of replaying it as m*n*k checked scalar accesses.
    // The explicit-zero line-2524 call is still validated above, but does not
    // execute a cubic multiplication whose result is multiplied by zero.
    let mut out = if alpha == 0.0 {
        Array2::zeros((m, n))
    } else {
        let mut product = match (transa, transb) {
            (GxtbSourceFieldTranspose::None, GxtbSourceFieldTranspose::None) => amat.dot(&bmat),
            #[cfg(feature = "gxtb-audit")]
            (GxtbSourceFieldTranspose::Transpose, GxtbSourceFieldTranspose::None) => {
                amat.t().dot(&bmat)
            }
            #[cfg(feature = "gxtb-audit")]
            (GxtbSourceFieldTranspose::None, GxtbSourceFieldTranspose::Transpose) => {
                amat.dot(&bmat.t())
            }
            #[cfg(feature = "gxtb-audit")]
            (GxtbSourceFieldTranspose::Transpose, GxtbSourceFieldTranspose::Transpose) => {
                amat.t().dot(&bmat.t())
            }
        };
        if alpha != 1.0 {
            product.mapv_inplace(|value| alpha * value);
        }
        product
    };
    if beta != 0.0 {
        out.scaled_add(beta, &cmat);
    }
    if let Some(((row, col), &value)) = out.indexed_iter().find(|(_, value)| !value.is_finite()) {
        return Err(Error::Numerical(format!(
            "g-xTB get_kfock source-field dgemm result({row},{col}) is invalid: {value}"
        )));
    }

    Ok(out)
}

/// Safe Rust source-field port of the closed g-xTB `wrap_dsymm` call.
///
/// The x64 decompile of `tblite_blas_level3_mp_wrap_dsymm_.a` shows defaults
/// `side='l'`, `uplo='u'`, `alpha=1`, `beta=0`, followed by a BLAS `dsymm`
/// call. This keeps that source-field primitive available to the recovered
/// `get_kfock` pipeline as `C = alpha * A_sym * B + beta * C` for
/// [`GxtbSourceFieldSymmSide::Left`] or
/// `C = alpha * B * A_sym + beta * C` for
/// [`GxtbSourceFieldSymmSide::Right`].
pub fn gxtb_source_field_dsymm(
    symmat: ArrayView2<'_, Real>,
    bmat: ArrayView2<'_, Real>,
    cmat: ArrayView2<'_, Real>,
    side: GxtbSourceFieldSymmSide,
    triangle: GxtbSourceFieldTriangle,
    alpha: Real,
    beta: Real,
) -> Result<Array2<Real>> {
    if !alpha.is_finite() || !beta.is_finite() {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm needs finite alpha/beta, got alpha={alpha} beta={beta}"
        )));
    }
    let (m, n) = bmat.dim();
    if cmat.dim() != (m, n) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm needs B/C matrices with the same shape, got B={:?} C={:?}",
            bmat.dim(),
            cmat.dim()
        )));
    }
    let sym_extent = match side {
        GxtbSourceFieldSymmSide::Left => m,
        #[cfg(feature = "gxtb-audit")]
        GxtbSourceFieldSymmSide::Right => n,
    };
    if symmat.dim() != (sym_extent, sym_extent) {
        return Err(Error::InvalidInput(format!(
            "g-xTB get_kfock source-field dsymm shape mismatch: side={side:?} needs symmetric A=({sym_extent}, {sym_extent}), got A={:?}, B={:?}, C={:?}",
            symmat.dim(),
            bmat.dim(),
            cmat.dim()
        )));
    }

    for (label, matrix) in [("B", bmat), ("C", cmat)] {
        if let Some(((row, col), &value)) =
            matrix.indexed_iter().find(|(_, value)| !value.is_finite())
        {
            return Err(Error::InvalidInput(format!(
                "g-xTB get_kfock source-field dsymm {label}({row},{col}) must be finite, got {value}"
            )));
        }
    }

    let mut symmetric = Array2::zeros((sym_extent, sym_extent));
    for row in 0..sym_extent {
        for col in 0..sym_extent {
            let (value, source_row, source_col) =
                source_field_sym_value(symmat, triangle, row, col);
            if !value.is_finite() {
                return Err(Error::InvalidInput(format!(
                    "g-xTB get_kfock source-field dsymm A({source_row},{source_col}) must be finite, got {value}"
                )));
            }
            symmetric[[row, col]] = value;
        }
    }

    // The x64 boundary is an actual DSYMM level-3 call.  Materialize the
    // selected triangle once, then use the existing pure-Rust GEMM backend;
    // this preserves side/uplo semantics without an O(n^3) Rust indexing loop.
    let mut out = if alpha == 0.0 {
        Array2::zeros((m, n))
    } else {
        let mut product = match side {
            GxtbSourceFieldSymmSide::Left => symmetric.dot(&bmat),
            #[cfg(feature = "gxtb-audit")]
            GxtbSourceFieldSymmSide::Right => bmat.dot(&symmetric),
        };
        if alpha != 1.0 {
            product.mapv_inplace(|value| alpha * value);
        }
        product
    };
    if beta != 0.0 {
        out.scaled_add(beta, &cmat);
    }
    if let Some(((row, col), &value)) = out.indexed_iter().find(|(_, value)| !value.is_finite()) {
        return Err(Error::Numerical(format!(
            "g-xTB get_kfock source-field dsymm result({row},{col}) is invalid: {value}"
        )));
    }

    Ok(out)
}

/// Apply the recovered line-1468 `var_4a0h` DSYMM source update.
///
/// The finite x64 `get_kfock` branch builds `var_c80h` from the current
/// `var_4a8h` descriptor, then calls
/// `wrap_dsymm(var_4a0h, var_c80h, var_760h, side=absent, uplo=absent,
/// alpha=absent, beta=absent)`. The Fortran wrapper defaults that to
/// left-side, upper-triangle, `alpha=1.0`, `beta=0.0`, so the scratch `var_760h`
/// is overwritten by the symmetric `var_4a0h * var_c80h` product.
pub fn gxtb_get_kfock_apply_density_overlap_dsymm_update(
    symmetric_source_matrix: ArrayView2<'_, Real>,
    right_source_matrix: ArrayView2<'_, Real>,
    density_overlap_scratch: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_dsymm(
        symmetric_source_matrix,
        right_source_matrix,
        density_overlap_scratch,
        GxtbSourceFieldSymmSide::Left,
        GxtbSourceFieldTriangle::Upper,
        1.0,
        0.0,
    )
}

/// Apply the recovered line-2524 explicit-zero DGEMM source update.
///
/// The x64 finite `get_kfock` branch calls
/// `wrap_dgemm(var_760h, var_4a0h, iStack_c20, transa=absent,
/// transb=absent, alpha=0.0, beta=absent)`. Since `wrap_dgemm` defaults an
/// absent `beta` to `0.0`, this evaluates the full descriptor-shaped operation
/// as `0.0 * (var_760 * var_4a0) + 0.0 * iStack_c20`. Keeping that explicit
/// multiplication here follows the paper/SI implementation policy for
/// binary-inactive or zero-scaled terms: validate and preserve the equation
/// shape instead of replacing it with an unlabeled zero fill.
#[cfg(feature = "gxtb-audit")]
pub fn gxtb_get_kfock_apply_line2524_zero_dgemm_update(
    density_overlap_source_matrix: ArrayView2<'_, Real>,
    symmetric_source_matrix: ArrayView2<'_, Real>,
    zero_dgemm_workspace: ArrayView2<'_, Real>,
) -> Result<Array2<Real>> {
    gxtb_source_field_dgemm(
        density_overlap_source_matrix,
        symmetric_source_matrix,
        zero_dgemm_workspace,
        GxtbSourceFieldTranspose::None,
        GxtbSourceFieldTranspose::None,
        0.0,
        0.0,
    )
}

fn source_field_op_shape(
    matrix: ArrayView2<'_, Real>,
    transpose: GxtbSourceFieldTranspose,
) -> (usize, usize) {
    match transpose {
        GxtbSourceFieldTranspose::None => matrix.dim(),
        #[cfg(feature = "gxtb-audit")]
        GxtbSourceFieldTranspose::Transpose => (matrix.ncols(), matrix.nrows()),
    }
}

fn source_field_sym_value(
    matrix: ArrayView2<'_, Real>,
    triangle: GxtbSourceFieldTriangle,
    row: usize,
    col: usize,
) -> (Real, usize, usize) {
    let (source_row, source_col) = match triangle {
        GxtbSourceFieldTriangle::Upper => {
            if row <= col {
                (row, col)
            } else {
                (col, row)
            }
        }
        #[cfg(feature = "gxtb-audit")]
        GxtbSourceFieldTriangle::Lower => {
            if row >= col {
                (row, col)
            } else {
                (col, row)
            }
        }
    };
    (matrix[[source_row, source_col]], source_row, source_col)
}
