//! Hierarchical low-rank matrix backend for atom-pair scalar kernels.
//!
//! The implementation is conservative: every admissible far block is compressed
//! only after the residual is explicitly checked.  Blocks that fail the tolerance
//! or compression-ratio test fall back to dense storage.

#[derive(Debug, Clone, Copy)]
pub struct HlrOptions {
    pub leaf_size: usize,
    /// Admissibility parameter.  A block pair is admissible when
    /// `max(diam(row), diam(col)) <= eta * dist(row, col)`.
    pub eta: f64,
    pub max_rank: usize,
    pub rel_tol: f64,
    pub abs_tol: f64,
    /// Avoid compression attempts for tiny blocks.
    pub min_compress_entries: usize,
    /// Keep a low-rank block only if `(m+n)*rank <= ratio*m*n`.
    pub min_compression_ratio: f64,
}

impl Default for HlrOptions {
    fn default() -> Self {
        Self {
            leaf_size: 64,
            eta: 1.5,
            max_rank: 32,
            rel_tol: 1.0e-12,
            abs_tol: 1.0e-14,
            min_compress_entries: 512,
            min_compression_ratio: 0.90,
        }
    }
}

impl HlrOptions {
    pub fn numerical_parity() -> Self {
        Self {
            rel_tol: 1.0e-13,
            abs_tol: 1.0e-15,
            ..Self::default()
        }
    }

    pub fn from_env(prefix: &str) -> Option<Self> {
        if std::env::var_os(prefix).is_none() {
            return None;
        }
        let mut options = Self::default();
        if let Some(value) = env_parse_usize(&format!("{}_LEAF", prefix)) {
            options.leaf_size = value.max(2);
        }
        if let Some(value) = env_parse_f64(&format!("{}_ETA", prefix)) {
            options.eta = value.max(1.0e-12);
        }
        if let Some(value) = env_parse_usize(&format!("{}_RANK", prefix)) {
            options.max_rank = value.max(1);
        }
        if let Some(value) = env_parse_f64(&format!("{}_RTOL", prefix)) {
            options.rel_tol = value.max(0.0);
        }
        if let Some(value) = env_parse_f64(&format!("{}_ATOL", prefix)) {
            options.abs_tol = value.max(0.0);
        }
        if let Some(value) = env_parse_usize(&format!("{}_MIN_ENTRIES", prefix)) {
            options.min_compress_entries = value.max(1);
        }
        if let Some(value) = env_parse_f64(&format!("{}_MIN_RATIO", prefix)) {
            options.min_compression_ratio = value.max(0.0);
        }
        Some(options)
    }
}

fn env_parse_usize(name: &str) -> Option<usize> {
    std::env::var(name).ok()?.parse().ok()
}

fn env_parse_f64(name: &str) -> Option<f64> {
    std::env::var(name).ok()?.parse().ok()
}

#[derive(Debug, Clone, Default)]
pub struct HlrStats {
    pub dense_blocks: usize,
    pub low_rank_blocks: usize,
    pub zero_blocks: usize,
    pub dense_entries: usize,
    pub stored_entries: usize,
    pub max_rank: usize,
    pub max_certified_residual: f64,
}

#[derive(Debug, Clone)]
struct Cluster {
    start: usize,
    end: usize,
    min: [f64; 3],
    max: [f64; 3],
    diameter: f64,
    left: Option<usize>,
    right: Option<usize>,
}

impl Cluster {
    #[inline]
    fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    fn is_leaf(&self) -> bool {
        self.left.is_none() && self.right.is_none()
    }
}

#[derive(Debug, Clone)]
enum HlrBlock {
    Dense {
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
        values: Vec<f64>,
    },
    LowRank {
        row_start: usize,
        row_end: usize,
        col_start: usize,
        col_end: usize,
        rank: usize,
        u: Vec<f64>,
        v: Vec<f64>,
        certified_residual: f64,
    },
}

#[derive(Debug, Clone)]
pub struct HlrMatrix {
    nrows: usize,
    ncols: usize,
    perm: Vec<usize>,
    clusters: Vec<Cluster>,
    blocks: Vec<HlrBlock>,
    stats: HlrStats,
    max_rank: usize,
}

#[derive(Debug, Clone, Default)]
pub struct HlrWorkspace {
    x_perm: Vec<f64>,
    y_perm: Vec<f64>,
    tmp: Vec<f64>,
}

impl HlrWorkspace {
    pub fn new() -> Self {
        Self::default()
    }
}

impl HlrMatrix {
    pub fn from_kernel<F>(coords: &[[f64; 3]], options: HlrOptions, mut entry: F) -> Self
    where
        F: FnMut(usize, usize) -> f64,
    {
        let n = coords.len();
        let mut perm: Vec<usize> = (0..n).collect();
        let mut clusters = Vec::new();
        let leaf_size = options.leaf_size.max(2);
        let root = build_cluster(&mut perm, 0, n, coords, leaf_size, &mut clusters);
        debug_assert_eq!(root, 0);

        let mut matrix = Self {
            nrows: n,
            ncols: n,
            perm,
            clusters,
            blocks: Vec::new(),
            stats: HlrStats::default(),
            max_rank: options.max_rank,
        };
        if n > 0 {
            matrix.build_blocks(root, root, &options, &mut entry);
        }
        matrix
    }

    pub fn from_dense(coords: &[[f64; 3]], values: &[f64], options: HlrOptions) -> Self {
        let n = coords.len();
        assert_eq!(values.len(), n * n);
        Self::from_kernel(coords, options, |i, j| values[i * n + j])
    }

    #[inline]
    pub fn nrows(&self) -> usize {
        self.nrows
    }

    #[inline]
    pub fn ncols(&self) -> usize {
        self.ncols
    }

    #[inline]
    pub fn stats(&self) -> &HlrStats {
        &self.stats
    }

    #[inline]
    pub fn storage_entries(&self) -> usize {
        self.stats.stored_entries
    }

    #[inline]
    pub fn dense_equivalent_entries(&self) -> usize {
        self.nrows * self.ncols
    }

    pub fn matvec_into(&self, x: &[f64], y: &mut [f64], alpha: f64) {
        let mut workspace = HlrWorkspace::new();
        self.matvec_with_workspace(x, y, alpha, &mut workspace);
    }

    pub fn matvec_with_workspace(
        &self,
        x: &[f64],
        y: &mut [f64],
        alpha: f64,
        workspace: &mut HlrWorkspace,
    ) {
        assert!(x.len() >= self.ncols);
        assert!(y.len() >= self.nrows);
        workspace.x_perm.resize(self.ncols, 0.0);
        workspace.y_perm.resize(self.nrows, 0.0);
        workspace.y_perm.fill(0.0);
        workspace.tmp.resize(self.max_rank.max(1), 0.0);

        for (pidx, &oidx) in self.perm.iter().enumerate() {
            workspace.x_perm[pidx] = x[oidx];
        }

        for block in &self.blocks {
            match block {
                HlrBlock::Dense {
                    row_start,
                    row_end,
                    col_start,
                    col_end,
                    values,
                } => {
                    let ncol = col_end - col_start;
                    for (li, pi) in (*row_start..*row_end).enumerate() {
                        let mut acc = 0.0;
                        let row = &values[li * ncol..(li + 1) * ncol];
                        for (lj, &aij) in row.iter().enumerate() {
                            acc += aij * workspace.x_perm[col_start + lj];
                        }
                        workspace.y_perm[pi] += acc;
                    }
                }
                HlrBlock::LowRank {
                    row_start,
                    row_end,
                    col_start,
                    col_end,
                    rank,
                    u,
                    v,
                    ..
                } => {
                    let r = *rank;
                    if r == 0 {
                        continue;
                    }
                    workspace.tmp[..r].fill(0.0);
                    for (lj, pj) in (*col_start..*col_end).enumerate() {
                        let xj = workspace.x_perm[pj];
                        for s in 0..r {
                            workspace.tmp[s] += v[lj * r + s] * xj;
                        }
                    }
                    for (li, pi) in (*row_start..*row_end).enumerate() {
                        let mut acc = 0.0;
                        for s in 0..r {
                            acc += u[li * r + s] * workspace.tmp[s];
                        }
                        workspace.y_perm[pi] += acc;
                    }
                }
            }
        }

        if alpha == 1.0 {
            for (pidx, &oidx) in self.perm.iter().enumerate() {
                y[oidx] += workspace.y_perm[pidx];
            }
        } else {
            for (pidx, &oidx) in self.perm.iter().enumerate() {
                y[oidx] += alpha * workspace.y_perm[pidx];
            }
        }
    }

    /// Apply this HLR matrix to a row-major batch of right hand sides.
    ///
    /// `x` and `y` are laid out as `[nrhs, ncols]` and `[nrhs, nrows]`.
    /// The operation is `y[r, :] += alpha * A * x[r, :]` for every row
    /// `r`, but each HLR block is visited only once for the whole batch.
    pub fn matmat_row_major_with_workspace(
        &self,
        nrhs: usize,
        x: &[f64],
        y: &mut [f64],
        alpha: f64,
        workspace: &mut HlrWorkspace,
    ) {
        assert!(x.len() >= nrhs * self.ncols);
        assert!(y.len() >= nrhs * self.nrows);
        if nrhs == 0 {
            return;
        }

        let x_len = nrhs * self.ncols;
        let y_len = nrhs * self.nrows;
        workspace.x_perm.resize(x_len, 0.0);
        workspace.y_perm.resize(y_len, 0.0);
        workspace.y_perm[..y_len].fill(0.0);
        workspace.tmp.resize(nrhs * self.max_rank.max(1), 0.0);

        for rhs in 0..nrhs {
            let x_base = rhs * self.ncols;
            for (pidx, &oidx) in self.perm.iter().enumerate() {
                workspace.x_perm[x_base + pidx] = x[x_base + oidx];
            }
        }

        for block in &self.blocks {
            match block {
                HlrBlock::Dense {
                    row_start,
                    row_end,
                    col_start,
                    col_end,
                    values,
                } => {
                    let ncol = col_end - col_start;
                    for (li, pi) in (*row_start..*row_end).enumerate() {
                        let row = &values[li * ncol..(li + 1) * ncol];
                        for rhs in 0..nrhs {
                            let x_base = rhs * self.ncols;
                            let mut acc = 0.0;
                            for (lj, &aij) in row.iter().enumerate() {
                                acc += aij * workspace.x_perm[x_base + col_start + lj];
                            }
                            workspace.y_perm[rhs * self.nrows + pi] += acc;
                        }
                    }
                }
                HlrBlock::LowRank {
                    row_start,
                    row_end,
                    col_start,
                    col_end,
                    rank,
                    u,
                    v,
                    ..
                } => {
                    let r = *rank;
                    if r == 0 {
                        continue;
                    }
                    let tmp_len = nrhs * r;
                    workspace.tmp[..tmp_len].fill(0.0);
                    for (lj, pj) in (*col_start..*col_end).enumerate() {
                        for rhs in 0..nrhs {
                            let xj = workspace.x_perm[rhs * self.ncols + pj];
                            let tmp_base = rhs * r;
                            for s in 0..r {
                                workspace.tmp[tmp_base + s] += v[lj * r + s] * xj;
                            }
                        }
                    }
                    for (li, pi) in (*row_start..*row_end).enumerate() {
                        for rhs in 0..nrhs {
                            let tmp_base = rhs * r;
                            let mut acc = 0.0;
                            for s in 0..r {
                                acc += u[li * r + s] * workspace.tmp[tmp_base + s];
                            }
                            workspace.y_perm[rhs * self.nrows + pi] += acc;
                        }
                    }
                }
            }
        }

        if alpha == 1.0 {
            for rhs in 0..nrhs {
                let y_base = rhs * self.nrows;
                for (pidx, &oidx) in self.perm.iter().enumerate() {
                    y[y_base + oidx] += workspace.y_perm[y_base + pidx];
                }
            }
        } else {
            for rhs in 0..nrhs {
                let y_base = rhs * self.nrows;
                for (pidx, &oidx) in self.perm.iter().enumerate() {
                    y[y_base + oidx] += alpha * workspace.y_perm[y_base + pidx];
                }
            }
        }
    }

    pub fn transpose_matvec_into(&self, x: &[f64], y: &mut [f64], alpha: f64) {
        let mut workspace = HlrWorkspace::new();
        self.transpose_matvec_with_workspace(x, y, alpha, &mut workspace);
    }

    pub fn transpose_matvec_with_workspace(
        &self,
        x: &[f64],
        y: &mut [f64],
        alpha: f64,
        workspace: &mut HlrWorkspace,
    ) {
        assert!(x.len() >= self.nrows);
        assert!(y.len() >= self.ncols);
        workspace.x_perm.resize(self.nrows, 0.0);
        workspace.y_perm.resize(self.ncols, 0.0);
        workspace.y_perm.fill(0.0);
        workspace.tmp.resize(self.max_rank.max(1), 0.0);

        for (pidx, &oidx) in self.perm.iter().enumerate() {
            workspace.x_perm[pidx] = x[oidx];
        }

        for block in &self.blocks {
            match block {
                HlrBlock::Dense {
                    row_start,
                    row_end,
                    col_start,
                    col_end,
                    values,
                } => {
                    let ncol = col_end - col_start;
                    for (li, pi) in (*row_start..*row_end).enumerate() {
                        let xi = workspace.x_perm[pi];
                        let row = &values[li * ncol..(li + 1) * ncol];
                        for (lj, &aij) in row.iter().enumerate() {
                            workspace.y_perm[col_start + lj] += aij * xi;
                        }
                    }
                }
                HlrBlock::LowRank {
                    row_start,
                    row_end,
                    col_start,
                    col_end,
                    rank,
                    u,
                    v,
                    ..
                } => {
                    let r = *rank;
                    if r == 0 {
                        continue;
                    }
                    workspace.tmp[..r].fill(0.0);
                    for (li, pi) in (*row_start..*row_end).enumerate() {
                        let xi = workspace.x_perm[pi];
                        for s in 0..r {
                            workspace.tmp[s] += u[li * r + s] * xi;
                        }
                    }
                    for (lj, pj) in (*col_start..*col_end).enumerate() {
                        let mut acc = 0.0;
                        for s in 0..r {
                            acc += v[lj * r + s] * workspace.tmp[s];
                        }
                        workspace.y_perm[pj] += acc;
                    }
                }
            }
        }

        if alpha == 1.0 {
            for (pidx, &oidx) in self.perm.iter().enumerate() {
                y[oidx] += workspace.y_perm[pidx];
            }
        } else {
            for (pidx, &oidx) in self.perm.iter().enumerate() {
                y[oidx] += alpha * workspace.y_perm[pidx];
            }
        }
    }

    fn build_blocks<F>(
        &mut self,
        row_node: usize,
        col_node: usize,
        options: &HlrOptions,
        entry: &mut F,
    ) where
        F: FnMut(usize, usize) -> f64,
    {
        let row = &self.clusters[row_node];
        let col = &self.clusters[col_node];
        let admissible = clusters_admissible(row, col, options.eta);
        let leaf_pair = row.is_leaf() && col.is_leaf();

        if admissible || leaf_pair {
            let block = self.make_block(row_node, col_node, admissible, options, entry);
            self.push_block(block);
            return;
        }

        match (row.left, row.right, col.left, col.right) {
            (Some(rl), Some(rr), Some(cl), Some(cr)) => {
                if row.len() >= col.len() {
                    self.build_blocks(rl, col_node, options, entry);
                    self.build_blocks(rr, col_node, options, entry);
                } else {
                    self.build_blocks(row_node, cl, options, entry);
                    self.build_blocks(row_node, cr, options, entry);
                }
            }
            (Some(rl), Some(rr), _, _) => {
                self.build_blocks(rl, col_node, options, entry);
                self.build_blocks(rr, col_node, options, entry);
            }
            (_, _, Some(cl), Some(cr)) => {
                self.build_blocks(row_node, cl, options, entry);
                self.build_blocks(row_node, cr, options, entry);
            }
            _ => {
                let block = self.make_block(row_node, col_node, false, options, entry);
                self.push_block(block);
            }
        }
    }

    fn make_block<F>(
        &self,
        row_node: usize,
        col_node: usize,
        admissible: bool,
        options: &HlrOptions,
        entry: &mut F,
    ) -> HlrBlock
    where
        F: FnMut(usize, usize) -> f64,
    {
        let row = &self.clusters[row_node];
        let col = &self.clusters[col_node];
        let m = row.len();
        let n = col.len();
        let entries = m * n;

        if admissible && entries >= options.min_compress_entries && options.max_rank > 0 {
            if let Some(block) = self.try_make_low_rank(row, col, options, entry) {
                return block;
            }
        }

        let mut values = Vec::with_capacity(entries);
        for pi in row.start..row.end {
            let oi = self.perm[pi];
            for pj in col.start..col.end {
                let oj = self.perm[pj];
                values.push(entry(oi, oj));
            }
        }
        HlrBlock::Dense {
            row_start: row.start,
            row_end: row.end,
            col_start: col.start,
            col_end: col.end,
            values,
        }
    }

    fn try_make_low_rank<F>(
        &self,
        row: &Cluster,
        col: &Cluster,
        options: &HlrOptions,
        entry: &mut F,
    ) -> Option<HlrBlock>
    where
        F: FnMut(usize, usize) -> f64,
    {
        let m = row.len();
        let n = col.len();
        let entries = m * n;
        let mut residual = vec![0.0; entries];
        let mut max_abs = 0.0_f64;
        for (li, pi) in (row.start..row.end).enumerate() {
            let oi = self.perm[pi];
            for (lj, pj) in (col.start..col.end).enumerate() {
                let oj = self.perm[pj];
                let value = entry(oi, oj);
                max_abs = max_abs.max(value.abs());
                residual[li * n + lj] = value;
            }
        }

        let tol = options.abs_tol + options.rel_tol * max_abs;
        if max_abs <= tol {
            return Some(HlrBlock::LowRank {
                row_start: row.start,
                row_end: row.end,
                col_start: col.start,
                col_end: col.end,
                rank: 0,
                u: Vec::new(),
                v: Vec::new(),
                certified_residual: max_abs,
            });
        }

        let max_rank = options.max_rank.min(m.min(n));
        let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);
        let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);

        for _ in 0..max_rank {
            let mut pivot_abs = 0.0_f64;
            let mut pivot_idx = 0usize;
            for (idx, &value) in residual.iter().enumerate() {
                let av = value.abs();
                if av > pivot_abs {
                    pivot_abs = av;
                    pivot_idx = idx;
                }
            }
            if pivot_abs <= tol {
                break;
            }

            let pivot_row = pivot_idx / n;
            let pivot_col = pivot_idx % n;
            let pivot = residual[pivot_idx];
            if pivot.abs() <= f64::MIN_POSITIVE {
                break;
            }

            let mut u = vec![0.0; m];
            let mut v = vec![0.0; n];
            for i in 0..m {
                u[i] = residual[i * n + pivot_col];
            }
            for j in 0..n {
                v[j] = residual[pivot_row * n + j] / pivot;
            }

            for i in 0..m {
                let ui = u[i];
                for j in 0..n {
                    residual[i * n + j] -= ui * v[j];
                }
            }

            u_cols.push(u);
            v_cols.push(v);
        }

        let certified_residual = residual.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        if certified_residual > tol {
            return None;
        }

        let rank = u_cols.len();
        if rank > 0 {
            let factor_entries = (m + n) * rank;
            if (factor_entries as f64) > options.min_compression_ratio * (entries as f64) {
                return None;
            }
        }

        let mut u = vec![0.0; m * rank];
        let mut v = vec![0.0; n * rank];
        for s in 0..rank {
            for i in 0..m {
                u[i * rank + s] = u_cols[s][i];
            }
            for j in 0..n {
                v[j * rank + s] = v_cols[s][j];
            }
        }

        Some(HlrBlock::LowRank {
            row_start: row.start,
            row_end: row.end,
            col_start: col.start,
            col_end: col.end,
            rank,
            u,
            v,
            certified_residual,
        })
    }

    fn push_block(&mut self, block: HlrBlock) {
        match &block {
            HlrBlock::Dense {
                row_start,
                row_end,
                col_start,
                col_end,
                values,
            } => {
                self.stats.dense_blocks += 1;
                self.stats.dense_entries += (row_end - row_start) * (col_end - col_start);
                self.stats.stored_entries += values.len();
            }
            HlrBlock::LowRank {
                row_start,
                row_end,
                col_start,
                col_end,
                rank,
                certified_residual,
                ..
            } => {
                if *rank == 0 {
                    self.stats.zero_blocks += 1;
                } else {
                    self.stats.low_rank_blocks += 1;
                }
                self.stats.dense_entries += (row_end - row_start) * (col_end - col_start);
                self.stats.stored_entries += (row_end - row_start + col_end - col_start) * rank;
                self.stats.max_rank = self.stats.max_rank.max(*rank);
                self.stats.max_certified_residual =
                    self.stats.max_certified_residual.max(*certified_residual);
            }
        }
        self.blocks.push(block);
    }
}

fn build_cluster(
    perm: &mut [usize],
    start: usize,
    end: usize,
    coords: &[[f64; 3]],
    leaf_size: usize,
    clusters: &mut Vec<Cluster>,
) -> usize {
    let (min, max) = bbox(&perm[start..end], coords);
    let diameter = bbox_diameter(min, max);
    let idx = clusters.len();
    clusters.push(Cluster {
        start,
        end,
        min,
        max,
        diameter,
        left: None,
        right: None,
    });

    if end - start > leaf_size {
        let axis = longest_axis(min, max);
        perm[start..end].sort_by(|&a, &b| coords[a][axis].total_cmp(&coords[b][axis]));
        let mid = start + (end - start) / 2;
        let left = build_cluster(perm, start, mid, coords, leaf_size, clusters);
        let right = build_cluster(perm, mid, end, coords, leaf_size, clusters);
        clusters[idx].left = Some(left);
        clusters[idx].right = Some(right);
    }

    idx
}

fn bbox(indices: &[usize], coords: &[[f64; 3]]) -> ([f64; 3], [f64; 3]) {
    if indices.is_empty() {
        return ([0.0; 3], [0.0; 3]);
    }
    let mut min = [f64::INFINITY; 3];
    let mut max = [f64::NEG_INFINITY; 3];
    for &idx in indices {
        for k in 0..3 {
            min[k] = min[k].min(coords[idx][k]);
            max[k] = max[k].max(coords[idx][k]);
        }
    }
    (min, max)
}

#[inline]
fn bbox_diameter(min: [f64; 3], max: [f64; 3]) -> f64 {
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn longest_axis(min: [f64; 3], max: [f64; 3]) -> usize {
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    if dx >= dy && dx >= dz {
        0
    } else if dy >= dz {
        1
    } else {
        2
    }
}

#[inline]
fn bbox_distance(a: &Cluster, b: &Cluster) -> f64 {
    let mut d2 = 0.0;
    for k in 0..3 {
        let gap = if a.max[k] < b.min[k] {
            b.min[k] - a.max[k]
        } else if b.max[k] < a.min[k] {
            a.min[k] - b.max[k]
        } else {
            0.0
        };
        d2 += gap * gap;
    }
    d2.sqrt()
}

#[inline]
fn clusters_admissible(a: &Cluster, b: &Cluster, eta: f64) -> bool {
    let dist = bbox_distance(a, b);
    dist > 0.0 && a.diameter.max(b.diameter) <= eta * dist
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_matvec<F: Fn(usize, usize) -> f64>(n: usize, entry: F, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut acc = 0.0;
            for j in 0..n {
                acc += entry(i, j) * x[j];
            }
            y[i] = acc;
        }
        y
    }

    fn dense_t_matvec<F: Fn(usize, usize) -> f64>(n: usize, entry: F, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; n];
        for i in 0..n {
            for j in 0..n {
                y[j] += entry(i, j) * x[i];
            }
        }
        y
    }

    #[test]
    fn test_hlr_exact_low_rank_channel_matches_dense() {
        let n = 96;
        let coords: Vec<[f64; 3]> = (0..n)
            .map(|i| [i as f64, ((i * 17) % 11) as f64, ((i * 7) % 5) as f64])
            .collect();
        let entry = |i: usize, j: usize| {
            let ai = 1.0 + 0.01 * i as f64;
            let bi = -0.2 + 0.03 * i as f64;
            let cj = 0.5 - 0.02 * j as f64;
            let dj = 0.1 + 0.015 * j as f64;
            ai * cj + bi * dj
        };
        let options = HlrOptions {
            leaf_size: 12,
            eta: 1.0,
            max_rank: 4,
            rel_tol: 1.0e-13,
            abs_tol: 1.0e-13,
            min_compress_entries: 1,
            min_compression_ratio: 1.0,
        };
        let hlr = HlrMatrix::from_kernel(&coords, options, entry);
        assert!(hlr.stats().low_rank_blocks > 0);

        let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let yd = dense_matvec(n, entry, &x);
        let mut yh = vec![0.0; n];
        let mut ws = HlrWorkspace::new();
        hlr.matvec_with_workspace(&x, &mut yh, 1.0, &mut ws);
        let max_diff = yd
            .iter()
            .zip(&yh)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1.0e-10, "max_diff={:e}", max_diff);

        let ytd = dense_t_matvec(n, entry, &x);
        let mut yth = vec![0.0; n];
        hlr.transpose_matvec_with_workspace(&x, &mut yth, 1.0, &mut ws);
        let max_t_diff = ytd
            .iter()
            .zip(&yth)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_t_diff < 1.0e-10, "max_t_diff={:e}", max_t_diff);
    }

    #[test]
    fn test_hlr_batched_matvec_matches_repeated_matvecs() {
        let n = 80;
        let nrhs = 4;
        let coords: Vec<[f64; 3]> = (0..n)
            .map(|i| [i as f64, ((i * 13) % 17) as f64, ((i * 5) % 7) as f64])
            .collect();
        let entry = |i: usize, j: usize| {
            let ai = 1.0 + 0.02 * i as f64;
            let bi = -0.3 + 0.01 * i as f64;
            let cj = 0.4 - 0.015 * j as f64;
            let dj = 0.2 + 0.02 * j as f64;
            ai * cj + bi * dj
        };
        let options = HlrOptions {
            leaf_size: 10,
            eta: 1.0,
            max_rank: 4,
            rel_tol: 1.0e-13,
            abs_tol: 1.0e-13,
            min_compress_entries: 1,
            min_compression_ratio: 1.0,
        };
        let hlr = HlrMatrix::from_kernel(&coords, options, entry);
        assert!(hlr.stats().low_rank_blocks > 0);

        let x: Vec<f64> = (0..nrhs * n)
            .map(|idx| ((idx as f64) * 0.071).cos())
            .collect();
        let mut expected = vec![0.125; nrhs * n];
        let mut repeated_workspace = HlrWorkspace::new();
        for rhs in 0..nrhs {
            let start = rhs * n;
            hlr.matvec_with_workspace(
                &x[start..start + n],
                &mut expected[start..start + n],
                -0.75,
                &mut repeated_workspace,
            );
        }

        let mut actual = vec![0.125; nrhs * n];
        let mut batch_workspace = HlrWorkspace::new();
        hlr.matmat_row_major_with_workspace(nrhs, &x, &mut actual, -0.75, &mut batch_workspace);

        let max_diff = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1.0e-10, "max_diff={:e}", max_diff);
    }

    #[test]
    fn test_hlr_falls_back_on_uncompressible_far_block() {
        let n = 64;
        let coords: Vec<[f64; 3]> = (0..n).map(|i| [i as f64, 0.0, 0.0]).collect();
        let entry = |i: usize, j: usize| (((i * 131 + j * 17 + 7) % 23) as f64) - 11.0;
        let options = HlrOptions {
            leaf_size: 8,
            eta: 2.0,
            max_rank: 2,
            rel_tol: 1.0e-15,
            abs_tol: 1.0e-15,
            min_compress_entries: 1,
            min_compression_ratio: 0.9,
        };
        let hlr = HlrMatrix::from_kernel(&coords, options, entry);
        assert!(hlr.stats().dense_blocks > 0);

        let x: Vec<f64> = (0..n).map(|i| 1.0 / (1.0 + i as f64)).collect();
        let yd = dense_matvec(n, entry, &x);
        let mut yh = vec![0.0; n];
        hlr.matvec_into(&x, &mut yh, 1.0);
        let max_diff = yd
            .iter()
            .zip(&yh)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1.0e-12, "max_diff={:e}", max_diff);
    }
}
