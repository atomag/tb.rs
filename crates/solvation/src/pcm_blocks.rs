//! Spatial blocks of the balanced Gaussian surface operators.
use crate::electrostatics::{gaussian_coulomb_scalar, gaussian_normal_scalar};
use crate::SurfacePoint;
#[path = "pcm_accuracy.rs"]
mod accuracy;
use accuracy::{Certificate, Region};
use nalgebra::{DMatrix, DMatrixView, DMatrixViewMut};
use std::f64::consts::PI;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Layer {
    Coulomb,
    Normal,
}

impl Layer {
    fn entry(self, a: &SurfacePoint, b: &SurfacePoint, diagonal: bool) -> f64 {
        if diagonal {
            let value = a.exponent * (2. / PI).sqrt();
            return match self {
                Self::Coulomb => value,
                Self::Normal => -value * a.area * a.exposure / (2. * a.radius),
            };
        }
        let delta: [f64; 3] = std::array::from_fn(|axis| a.center[axis] - b.center[axis]);
        let r2 = delta.iter().map(|v| v * v).sum();
        let alpha = a.exponent * (b.exponent / a.exponent.hypot(b.exponent));
        let kernel = match self {
            Self::Coulomb => gaussian_coulomb_scalar(r2, alpha),
            Self::Normal => {
                gaussian_normal_scalar(r2, alpha)
                    * b.area
                    * delta.iter().zip(b.normal).map(|(v, n)| v * n).sum::<f64>()
            }
        };
        kernel
    }
}

pub(super) enum Partition {
    Leaf,
    Branch(Box<[Partition; 2]>),
}

impl Partition {
    pub fn new(points: &[SurfacePoint], indices: &mut [usize], tolerance: f64) -> Self {
        let bounds: [(f64, f64); 3] = std::array::from_fn(|a| {
            indices
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &i| {
                    (lo.min(points[i].center[a]), hi.max(points[i].center[a]))
                })
        });
        let spans = bounds.map(|(lo, hi)| hi - lo);
        let mut axes = [0, 1, 2];
        axes.sort_by(|&a, &b| spans[b].total_cmp(&spans[a]));
        // Estimate the order of a Laplace expansion from the transverse extent
        // divided by the distance to the other half's center. This predicts
        // work only. The measured cross residual controls the retained rank.
        let transverse = spans[axes[1]].hypot(spans[axes[2]]);
        let ratio = transverse / (transverse + spans[axes[0]]);
        let order = if transverse > 0. {
            (tolerance.ln() / ratio.ln()).ceil()
        } else {
            1.
        };
        let rank = (order + 1.).powi(2);
        // Factor two children, solve their two rank panels, then factor the
        // 2r interface. Compare with n³/3 for one Cholesky leaf.
        let n = indices.len() as f64;
        let split =
            n.powi(3) / 12. + 1.5 * n * n * rank + 3. * n * rank * rank + (2. * rank).powi(3) / 3.;
        if indices.len() < 2 || split >= n.powi(3) / 3. {
            return Self::Leaf;
        }
        let axis = axes[0];
        let middle = indices.len() / 2;
        indices.select_nth_unstable_by(middle, |&i, &j| {
            points[i].center[axis]
                .total_cmp(&points[j].center[axis])
                .then(i.cmp(&j))
        });
        let (left, right) = indices.split_at_mut(middle);
        Self::Branch(Box::new([
            Self::new(points, left, tolerance),
            Self::new(points, right, tolerance),
        ]))
    }
}

#[derive(Clone, Debug)]
pub(super) struct Product {
    pub u: DMatrix<f64>,
    pub v: DMatrix<f64>,
}

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Accuracy {
    pub norm: f64,
    pub error: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cross_residual_checks_unvisited_rows() {
        let diagonal = [1e-6, 1., 1., 1e-6];
        let entry = |i: usize, j: usize| if i == j { diagonal[i] } else { 0. };
        let mut accuracy = Accuracy::default();
        let p = Product::sample_rows(
            4,
            4,
            |i| (0..4).map(|j| entry(i, j)).collect(),
            |j| (0..4).map(|i| entry(i, j)).collect(),
            |u, v, rows, _, _| {
                let a = DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(&diagonal));
                let error = &a - u * v.transpose();
                let next = (0..4)
                    .filter(|&i| !rows[i])
                    .max_by(|&i, &j| error.row(i).norm().total_cmp(&error.row(j).norm()));
                accuracy = Accuracy {
                    norm: a.norm(),
                    error: error.norm(),
                };
                next.filter(|_| accuracy.error > 1e-3 * accuracy.norm)
            },
            1e-3,
        );
        let expected = DMatrix::from_diagonal(&nalgebra::DVector::from_column_slice(&diagonal));
        assert!((&p.u * p.v.transpose() - expected).norm() <= 1e-3 * accuracy.norm);
        assert!(accuracy.error <= 1e-3 * accuracy.norm);
    }
}

impl Accuracy {
    fn include(&mut self, other: Self) {
        self.norm = self.norm.hypot(other.norm);
        self.error = self.error.hypot(other.error);
    }
}

impl Product {
    fn surface(
        points: &[SurfacePoint],
        rows: &[usize],
        columns: &[usize],
        trees: [&Partition; 2],
        layer: Layer,
        tol: f64,
    ) -> (Self, Accuracy) {
        let n = rows.len();
        let m = columns.len();
        let left = Region::new(points, rows, trees[0], 0);
        let right = Region::new(points, columns, trees[1], 0);
        let entry = |i: usize, j: usize| layer.entry(&points[rows[i]], &points[columns[j]], false);
        let mut accuracy = Accuracy::default();
        let product = Self::sample_rows(
            n,
            m,
            |i| (0..m).map(|j| entry(i, j)).collect(),
            |j| (0..n).map(|i| entry(i, j)).collect(),
            |u, v, used_rows, used_columns, estimate| {
                let mut cert = Certificate {
                    points,
                    rows,
                    columns,
                    layer,
                    u,
                    v,
                    used_rows,
                    used_columns,
                    absolute_tolerance: tol * estimate / ((n as f64) * (m as f64)).sqrt(),
                    accuracy: Accuracy::default(),
                    missed: None,
                    worst: 0.,
                };
                cert.check(&left, &right);
                accuracy = cert.accuracy;
                cert.missed.filter(|_| accuracy.error > tol * accuracy.norm)
            },
            tol,
        );
        (product, accuracy)
    }

    pub fn sample_rows(
        n: usize,
        m: usize,
        row_values: impl Fn(usize) -> Vec<f64>,
        column_values: impl Fn(usize) -> Vec<f64>,
        mut next_missed_row: impl FnMut(
            DMatrixView<f64>,
            DMatrixView<f64>,
            &[bool],
            &[bool],
            f64,
        ) -> Option<usize>,
        tol: f64,
    ) -> Self {
        let mut us: Vec<f64> = Vec::new();
        let mut vs: Vec<f64> = Vec::new();
        let mut rows = vec![false; n];
        let mut columns = vec![false; m];
        let mut pivot = n / 2;
        let mut norm: f64 = 0.;
        let mut small = false;
        let mut inspect =
            |us: &[f64], vs: &[f64], rows: &[bool], columns: &[bool], estimate: f64| {
                let rank = us.len() / n;
                next_missed_row(
                    DMatrixView::from_slice(us, n, rank),
                    DMatrixView::from_slice(vs, m, rank),
                    rows,
                    columns,
                    estimate,
                )
            };
        loop {
            let mut row = row_values(pivot);
            for (u, v) in us.chunks_exact(n).zip(vs.chunks_exact(m)) {
                let a = u[pivot];
                for (r, &vj) in row.iter_mut().zip(v) {
                    *r -= a * vj;
                }
            }
            rows[pivot] = true;
            let Some(j) = (0..m)
                .filter(|&j| !columns[j])
                .max_by(|&i, &j| row[i].abs().total_cmp(&row[j].abs()))
            else {
                inspect(&us, &vs, &rows, &columns, norm);
                break;
            };
            if row[j] == 0. {
                if let Some(i) = rows.iter().position(|&used| !used) {
                    pivot = i;
                    continue;
                }
                inspect(&us, &vs, &rows, &columns, norm);
                break;
            }
            let mut col = column_values(j);
            for (u, v) in us.chunks_exact(n).zip(vs.chunks_exact(m)) {
                let a = v[j];
                for (r, &ui) in col.iter_mut().zip(u) {
                    *r -= a * ui;
                }
            }
            let divisor = row[j];
            for value in &mut row {
                *value /= divisor;
            }
            let term = col.iter().map(|x| x * x).sum::<f64>().sqrt()
                * row.iter().map(|x| x * x).sum::<f64>().sqrt();
            norm = norm.max(term);
            let next = (0..n)
                .filter(|&i| !rows[i])
                .max_by(|&i, &j| col[i].abs().total_cmp(&col[j].abs()));
            us.extend(col);
            vs.extend(row);
            columns[j] = true;
            let stop = term <= tol * norm;
            if (small && stop) || next.is_none() || us.len() / n == m {
                if let Some(i) = inspect(&us, &vs, &rows, &columns, norm) {
                    pivot = i;
                    small = false;
                    continue;
                }
                break;
            }
            let i = next.unwrap();
            pivot = if stop {
                rows.iter().position(|&used| !used).unwrap_or(i)
            } else {
                i
            };
            small = stop;
        }
        let r = us.len() / n;
        Self {
            u: DMatrix::from_vec(n, r, us),
            v: DMatrix::from_vec(m, r, vs),
        }
    }

    pub fn apply(&self, x: DMatrixView<f64>, mut y: DMatrixViewMut<f64>, tr: bool) {
        let (u, v) = if tr {
            (&self.v, &self.u)
        } else {
            (&self.u, &self.v)
        };
        y.gemm(1., u, &v.tr_mul(&x), 1.);
    }
}

#[derive(Clone, Debug)]
pub(super) enum Blocks {
    Leaf(DMatrix<f64>),
    Packed {
        table: Arc<DMatrix<f64>>,
        diagonal: Vec<f64>,
    },
    Split {
        children: Box<[Blocks; 2]>,
        upper: Product,
        lower: Option<Product>,
    },
}

impl Blocks {
    pub fn build(
        tree: &Partition,
        points: &[SurfacePoint],
        indices: &[usize],
        double: bool,
        tol: f64,
        h: &mut Accuracy,
        u: &mut Accuracy,
    ) -> (Self, Option<Self>) {
        let n = indices.len();
        match tree {
            Partition::Leaf => {
                let mut single = DMatrix::zeros(n, n);
                let mut normal = double.then(|| DMatrix::zeros(n, n));
                for (j, &pj) in indices.iter().enumerate() {
                    let b = &points[pj];
                    let diagonal = b.exponent * (2. / PI).sqrt();
                    single[(j, j)] = diagonal;
                    if let Some(layer) = &mut normal {
                        layer[(j, j)] = -diagonal * b.area * b.exposure / (2. * b.radius);
                    }
                    for (i, &pi) in indices[..j].iter().enumerate() {
                        let a = &points[pi];
                        let delta: [f64; 3] = std::array::from_fn(|k| a.center[k] - b.center[k]);
                        let r2 = delta.iter().map(|v| v * v).sum();
                        let alpha = a.exponent * (b.exponent / a.exponent.hypot(b.exponent));
                        let weight = a.exposure.sqrt() * b.exposure.sqrt();
                        let potential = if let Some(layer) = &mut normal {
                            let (s, g) = crate::electrostatics::gaussian_layers(
                                crate::dual::Jet::from(r2),
                                alpha,
                            );
                            let radial = g.v * weight;
                            layer[(i, j)] = radial
                                * b.area
                                * delta.iter().zip(b.normal).map(|(v, n)| v * n).sum::<f64>();
                            layer[(j, i)] = -radial
                                * a.area
                                * delta.iter().zip(a.normal).map(|(v, n)| v * n).sum::<f64>();
                            s
                        } else {
                            gaussian_coulomb_scalar(r2, alpha)
                        };
                        single[(i, j)] = potential * weight;
                        single[(j, i)] = single[(i, j)];
                    }
                }
                h.include(Accuracy {
                    norm: single.norm(),
                    error: 0.,
                });
                (
                    Self::Leaf(single),
                    normal.map(|matrix| {
                        u.include(Accuracy {
                            norm: matrix.norm(),
                            error: 0.,
                        });
                        Self::Leaf(matrix)
                    }),
                )
            }
            Partition::Branch(parts) => {
                let l = n / 2;
                let (left, ul) = Self::build(&parts[0], points, &indices[..l], double, tol, h, u);
                let (right, ur) = Self::build(&parts[1], points, &indices[l..], double, tol, h, u);
                let cross = |layer, rows: &[usize], cols: &[usize], trees: [&Partition; 2]| {
                    let (mut result, bound) =
                        Product::surface(points, rows, cols, trees, layer, tol);
                    for mut col in result.u.column_iter_mut() {
                        for (x, &i) in col.iter_mut().zip(rows) {
                            *x *= points[i].exposure.sqrt();
                        }
                    }
                    for mut col in result.v.column_iter_mut() {
                        for (x, &j) in col.iter_mut().zip(cols) {
                            *x *= points[j].exposure.sqrt();
                        }
                    }
                    (result, bound)
                };
                let (rows, cols) = indices.split_at(l);
                let (upper, bound) = cross(Layer::Coulomb, rows, cols, [&parts[0], &parts[1]]);
                h.include(bound);
                h.include(bound);
                let single = Self::Split {
                    children: Box::new([left, right]),
                    upper,
                    lower: None,
                };
                let normal = ul.zip(ur).map(|(left, right)| {
                    let (upper, ac) = cross(Layer::Normal, rows, cols, [&parts[0], &parts[1]]);
                    let (lower, bc) = cross(Layer::Normal, cols, rows, [&parts[1], &parts[0]]);
                    u.include(ac);
                    u.include(bc);
                    Self::Split {
                        children: Box::new([left, right]),
                        upper,
                        lower: Some(lower),
                    }
                });
                (single, normal)
            }
        }
    }

    pub fn apply_add(&self, x: DMatrixView<f64>, mut y: DMatrixViewMut<f64>, tr: bool) {
        match self {
            Self::Packed { table, diagonal } => {
                let n = table.nrows();
                if x.ncols() == 1 {
                    for j in 0..n {
                        let col = table.column(j);
                        let upper = col.rows(0, j);
                        let add = upper.dot(&x.column(0).rows(0, j));
                        y[(j, 0)] += diagonal[j] * x[(j, 0)] + add;
                        y.column_mut(0).rows_mut(0, j).axpy(x[(j, 0)], &upper, 1.);
                    }
                } else {
                    // Each diagonal tile uses at most one source panel of scratch.
                    let width = (n * x.ncols()).isqrt().max(1).min(n);
                    for j in (0..n).step_by(width) {
                        let w = width.min(n - j);
                        let upper = table.view((0, j), (j, w));
                        y.rows_mut(0, j).gemm(1., &upper, &x.rows(j, w), 1.);
                        y.rows_mut(j, w).gemm_tr(1., &upper, &x.rows(0, j), 1.);
                        let tile = DMatrix::from_fn(w, w, |a, b| {
                            if a == b {
                                diagonal[j + a]
                            } else {
                                table[(j + a.min(b), j + a.max(b))]
                            }
                        });
                        y.rows_mut(j, w).gemm(1., &tile, &x.rows(j, w), 1.);
                    }
                }
            }
            Self::Leaf(a) if tr => y.gemm_tr(1., a, &x, 1.),
            Self::Leaf(a) => y.gemm(1., a, &x, 1.),
            Self::Split {
                children,
                upper,
                lower,
            } => {
                let (l, r) = (upper.u.nrows(), upper.v.nrows());
                children[0].apply_add(x.rows(0, l), y.rows_mut(0, l), tr);
                children[1].apply_add(x.rows(l, r), y.rows_mut(l, r), tr);
                if tr {
                    upper.apply(x.rows(0, l), y.rows_mut(l, r), true);
                    lower.as_ref().unwrap_or(upper).apply(
                        x.rows(l, r),
                        y.rows_mut(0, l),
                        lower.is_some(),
                    );
                } else {
                    upper.apply(x.rows(l, r), y.rows_mut(0, l), false);
                    lower.as_ref().unwrap_or(upper).apply(
                        x.rows(0, l),
                        y.rows_mut(l, r),
                        lower.is_none(),
                    );
                }
            }
        }
    }

    pub fn apply(&self, x: &DMatrix<f64>, tr: bool) -> DMatrix<f64> {
        let mut y = DMatrix::zeros(x.nrows(), x.ncols());
        self.apply_add(x.as_view(), y.as_view_mut(), tr);
        y
    }

    pub fn elements(&self) -> usize {
        match self {
            Self::Leaf(a) => a.len(),
            Self::Packed { diagonal, .. } => diagonal.len(),
            Self::Split {
                children,
                upper,
                lower,
            } => {
                children.iter().map(Self::elements).sum::<usize>()
                    + upper.u.len()
                    + upper.v.len()
                    + lower.as_ref().map_or(0, |p| p.u.len() + p.v.len())
            }
        }
    }
}
