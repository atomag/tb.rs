//! The prepared PCM factor and its balanced surface operators.
use crate::pcm_blocks::{Accuracy, Blocks, Partition, Product};
use crate::{PcmModel, SolvationError, SolvationResult, SurfacePoint};
use nalgebra::{linalg::LU, DMatrix, DMatrixView, DMatrixViewMut, Dyn};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

// This is the backward-error threshold of the discrete PCM solve.
pub(super) const SOLVE_TOLERANCE: f64 = 1e-10;

#[derive(Clone, Debug)]
enum Leaf {
    Positive(Arc<DMatrix<f64>>),
    General(LU<f64, Dyn, Dyn>),
}

impl Leaf {
    fn new(matrix: DMatrix<f64>) -> SolvationResult<Self> {
        let lu = matrix.lu();
        if !lu.is_invertible() {
            return Err(SolvationError::ConvergenceFailed(
                "singular PCM surface equation".into(),
            ));
        }
        Ok(Self::General(lu))
    }

    fn solve(&self, mut x: DMatrixViewMut<f64>, tr: bool) {
        if x.nrows() == 0 || x.ncols() == 0 {
            return;
        }
        match self {
            Self::Positive(l) => {
                triangular(l.as_view(), x.as_view_mut(), true, false, false);
                triangular(l.as_view(), x, true, false, true);
            }
            Self::General(lu) => {
                let table = lu.lu_internal().as_view();
                if tr {
                    triangular(table, x.as_view_mut(), false, false, true);
                    triangular(table, x.as_view_mut(), true, true, true);
                    lu.p().inv_permute_rows(&mut x);
                } else {
                    lu.p().permute_rows(&mut x);
                    triangular(table, x.as_view_mut(), true, true, false);
                    triangular(table, x, false, false, false);
                }
            }
        }
    }

    fn elements(&self) -> usize {
        match self {
            Self::Positive(chol) => chol.len(),
            Self::General(lu) => lu.lu_internal().len(),
        }
    }
}

/// Block substitution. nalgebra 0.35 dispatches to matrixmultiply only
/// when all matrix-product dimensions exceed five.
fn triangular(a: DMatrixView<f64>, mut x: DMatrixViewMut<f64>, lower: bool, unit: bool, tr: bool) {
    let n = a.nrows();
    let l = n / 2;
    if l <= 5 || x.ncols() <= 5 {
        match (lower, unit, tr) {
            (true, true, true) => {
                for mut col in x.column_iter_mut() {
                    for i in (0..n).rev() {
                        let size = n - i - 1;
                        col[i] -= a.column(i).rows(i + 1, size).dot(&col.rows(i + 1, size));
                    }
                }
            }
            (true, true, false) => {
                a.solve_lower_triangular_with_diag_mut(&mut x, 1.);
            }
            (true, false, true) => {
                a.tr_solve_lower_triangular_mut(&mut x);
            }
            (true, false, false) => {
                a.solve_lower_triangular_mut(&mut x);
            }
            (false, _, true) => {
                a.tr_solve_upper_triangular_mut(&mut x);
            }
            (false, _, false) => {
                a.solve_upper_triangular_mut(&mut x);
            }
        }
        return;
    }
    let r = n - l;
    let left = a.view((0, 0), (l, l));
    let right = a.view((l, l), (r, r));
    let (mut top, mut bottom) = x.rows_range_pair_mut(..l, l..);
    if lower != tr {
        triangular(left, top.as_view_mut(), lower, unit, tr);
        if tr {
            bottom.gemm_tr(-1., &a.view((0, l), (l, r)), &top, 1.);
        } else {
            bottom.gemm(-1., &a.view((l, 0), (r, l)), &top, 1.);
        }
        triangular(right, bottom, lower, unit, tr);
    } else {
        triangular(right, bottom.as_view_mut(), lower, unit, tr);
        if tr {
            top.gemm_tr(-1., &a.view((l, 0), (r, l)), &bottom, 1.);
        } else {
            top.gemm(-1., &a.view((0, l), (l, r)), &bottom, 1.);
        }
        triangular(left, top, lower, unit, tr);
    }
}

/// Factor the lower triangle and preserve the physical upper triangle.
fn cholesky(a: &mut DMatrix<f64>) -> SolvationResult<()> {
    let n = a.nrows();
    // The diagonal product uses at most one column of scratch.
    let width = n.isqrt().max(1);
    for j in (0..n).step_by(width) {
        let w = width.min(n - j);
        let (prior, rest) = a.as_mut_slice().split_at_mut(j * n);
        let mut panel = DMatrixViewMut::from_slice(&mut rest[..n * w], n, w);
        if j > 0 {
            let pivot_rows = nalgebra::MatrixView::from_slice_with_strides_generic(
                &prior[j..],
                Dyn(j),
                Dyn(w),
                Dyn(n),
                nalgebra::Const::<1>,
            );
            let past = DMatrixView::from_slice(prior, n, j);
            let diag = past.rows(j, w) * pivot_rows;
            for k in 0..w {
                for i in k..w {
                    panel[(j + i, k)] -= diag[(i, k)];
                }
            }
            let start = j + w;
            if start < n {
                panel.rows_mut(start, n - start).gemm(
                    -1.,
                    &past.rows(start, n - start),
                    &pivot_rows,
                    1.,
                );
            }
        }
        for k in 0..w {
            let i = j + k;
            for t in 0..k {
                let value = panel[(i, t)];
                let (mut dst, src) = panel.columns_range_pair_mut(k, t);
                dst.rows_mut(i, n - i).axpy(-value, &src.rows(i, n - i), 1.);
            }
            let pivot = panel[(i, k)].sqrt();
            if !pivot.is_finite() || pivot == 0. {
                return Err(SolvationError::ConvergenceFailed(
                    "PCM Coulomb factor is singular".into(),
                ));
            }
            panel[(i, k)] = pivot;
            panel
                .column_mut(k)
                .rows_mut(i + 1, n - i - 1)
                .unscale_mut(pivot);
        }
    }
    Ok(())
}

#[derive(Clone, Debug)]
enum Factor {
    Leaf(Leaf),
    Split {
        children: Box<[Factor; 2]>,
        left: DMatrix<f64>,
        right: DMatrix<f64>,
        transpose: Option<(DMatrix<f64>, DMatrix<f64>)>,
        interface: Leaf,
    },
}

impl Factor {
    /// Factor a diagonal shift plus a multiple of a primitive operator.
    fn build(blocks: &mut Blocks, scale: f64, shift: f64, positive: bool) -> SolvationResult<Self> {
        match blocks {
            Blocks::Leaf(a) if positive => {
                let diagonal = a.diagonal().as_slice().to_vec();
                cholesky(a)?;
                let table = Arc::new(std::mem::take(a));
                *blocks = Blocks::Packed {
                    table: Arc::clone(&table),
                    diagonal,
                };
                Ok(Self::Leaf(Leaf::Positive(table)))
            }
            Blocks::Packed { .. } => unreachable!("PCM leaf already owns its factor"),
            Blocks::Leaf(a) => {
                let mut matrix = &*a * scale;
                for i in 0..a.nrows() {
                    matrix[(i, i)] += shift;
                }
                Ok(Self::Leaf(Leaf::new(matrix)?))
            }
            Blocks::Split {
                children,
                upper,
                lower,
            } => {
                let factors = Box::new([
                    Self::build(&mut children[0], scale, shift, positive)?,
                    Self::build(&mut children[1], scale, shift, positive)?,
                ]);
                Self::couple(factors, upper, lower.as_ref(), scale)
            }
        }
    }

    fn couple(
        children: Box<[Factor; 2]>,
        upper: &Product,
        lower: Option<&Product>,
        scale: f64,
    ) -> SolvationResult<Self> {
        // Woodbury for diag(A,D) + [[0,UVᵀ],[L Wᵀ,0]]. The two
        // child factors also supply all transposed and multi-source solves.
        let (l, w) = lower.map_or((&upper.v, &upper.u), |p| (&p.u, &p.v));
        let mut left = upper.u.clone();
        children[0].solve(left.as_view_mut(), false);
        let mut right = l.clone();
        children[1].solve(right.as_view_mut(), false);
        let (ku, kl) = (left.ncols(), right.ncols());
        let mut small = DMatrix::identity(ku + kl, ku + kl);
        small
            .view_mut((0, ku), (ku, kl))
            .gemm_tr(scale, &upper.v, &right, 0.);
        small
            .view_mut((ku, 0), (kl, ku))
            .gemm_tr(scale, w, &left, 0.);
        let transpose = lower.map(|_| {
            let mut gl = w.clone();
            let mut gr = upper.v.clone();
            children[0].solve(gl.as_view_mut(), true);
            children[1].solve(gr.as_view_mut(), true);
            (gl, gr)
        });
        // Store the physical coupling scale in the interface inverse.
        small /= scale;
        Ok(Self::Split {
            children,
            left,
            right,
            transpose,
            interface: Leaf::new(small)?,
        })
    }

    fn solve(&self, mut b: DMatrixViewMut<f64>, tr: bool) {
        match self {
            Self::Leaf(f) => f.solve(b, tr),
            Self::Split {
                children,
                left,
                right,
                transpose,
                interface,
            } => {
                let (nl, nr) = (left.nrows(), right.nrows());
                let (ku, kl) = (left.ncols(), right.ncols());
                let (gl, gr) = transpose.as_ref().map_or((left, right), |(l, r)| (l, r));
                let mut z = DMatrix::zeros(ku + kl, b.ncols());
                if tr {
                    z.rows_mut(0, ku).gemm_tr(1., left, &b.rows(0, nl), 0.);
                    z.rows_mut(ku, kl).gemm_tr(1., right, &b.rows(nl, nr), 0.);
                } else {
                    z.rows_mut(0, ku).gemm_tr(1., gr, &b.rows(nl, nr), 0.);
                    z.rows_mut(ku, kl).gemm_tr(1., gl, &b.rows(0, nl), 0.);
                }
                interface.solve(z.as_view_mut(), tr);
                children[0].solve(b.rows_mut(0, nl), tr);
                children[1].solve(b.rows_mut(nl, nr), tr);
                if tr {
                    b.rows_mut(0, nl).gemm(-1., gl, &z.rows(ku, kl), 1.);
                    b.rows_mut(nl, nr).gemm(-1., gr, &z.rows(0, ku), 1.);
                } else {
                    b.rows_mut(0, nl).gemm(-1., left, &z.rows(0, ku), 1.);
                    b.rows_mut(nl, nr).gemm(-1., right, &z.rows(ku, kl), 1.);
                }
            }
        }
    }

    fn elements(&self) -> usize {
        match self {
            Self::Leaf(f) => f.elements(),
            Self::Split {
                children,
                left,
                right,
                transpose,
                interface,
            } => {
                children.iter().map(Self::elements).sum::<usize>()
                    + left.len()
                    + right.len()
                    + interface.elements()
                    + transpose.as_ref().map_or(0, |(l, r)| l.len() + r.len())
            }
        }
    }
}

// Accumulated symmetric low-rank updates U Vᵀ + V Uᵀ from ancestor blocks.
fn symmetric_product(
    h: &Blocks,
    u: &Blocks,
    k: f64,
    updates: &[Product],
) -> SolvationResult<Factor> {
    match (h, u) {
        (Blocks::Leaf(h), Blocks::Leaf(u)) => {
            let product = u * h;
            let mut a = h.clone();
            for j in 0..a.ncols() {
                for i in 0..a.nrows() {
                    a[(i, j)] -= k * (product[(i, j)] + product[(j, i)]);
                }
            }
            for p in updates {
                a.gemm(-1., &p.u, &p.v.transpose(), 1.);
                a.gemm(-1., &p.v, &p.u.transpose(), 1.);
            }
            Ok(Factor::Leaf(Leaf::new(a)?))
        }
        (
            Blocks::Split {
                children: hc,
                upper: ab,
                ..
            },
            Blocks::Split {
                children: uc,
                upper: cd,
                lower: Some(ef),
            },
        ) => {
            // H - k(UH + HUᵀ). Off-diagonal products require child
            // applications. Each diagonal child receives one symmetric dyad.
            let (a, b, c, d, e, f) = (&ab.u, &ab.v, &cd.u, &cd.v, &ef.u, &ef.v);
            let (nl, nr) = (a.nrows(), b.nrows());
            let mut left_updates = Vec::new();
            let mut right_updates = Vec::new();
            let mut terms = vec![
                Product {
                    u: a - uc[0].apply(a, false) * k,
                    v: b.clone(),
                },
                Product {
                    u: a.clone(),
                    v: uc[1].apply(b, false) * (-k),
                },
                Product {
                    u: c.clone(),
                    v: hc[1].apply(d, false) * (-k),
                },
                Product {
                    u: hc[0].apply(f, false) * (-k),
                    v: e.clone(),
                },
            ];
            for p in updates {
                let left = Product {
                    u: p.u.rows(0, nl).into_owned(),
                    v: p.v.rows(0, nl).into_owned(),
                };
                let right = Product {
                    u: p.u.rows(nl, nr).into_owned(),
                    v: p.v.rows(nl, nr).into_owned(),
                };
                terms.push(Product {
                    u: -&left.u,
                    v: right.v.clone(),
                });
                terms.push(Product {
                    u: -&left.v,
                    v: right.u.clone(),
                });
                left_updates.push(left);
                right_updates.push(right);
            }
            left_updates.push(Product {
                u: (c * d.tr_mul(b)) * k,
                v: a.clone(),
            });
            right_updates.push(Product {
                u: (e * f.tr_mul(a)) * k,
                v: b.clone(),
            });
            let sample = |row: usize, transpose: bool| {
                let n = if transpose { nl } else { nr };
                let mut values = nalgebra::DVector::zeros(n);
                for p in &terms {
                    let (target, source) = if transpose {
                        (&p.u, &p.v)
                    } else {
                        (&p.v, &p.u)
                    };
                    values.gemv(1., target, &source.row(row).transpose(), 1.);
                }
                values.as_slice().to_vec()
            };
            // This approximation preconditions the product equation. Every
            // right-hand side is checked against the certified primitive layers.
            let upper = Product::sample_rows(
                nl,
                nr,
                |i| sample(i, false),
                |j| sample(j, true),
                |_, _, _, _, _| None,
                SOLVE_TOLERANCE / (nl + nr) as f64,
            );
            let children = Box::new([
                symmetric_product(&hc[0], &uc[0], k, &left_updates)?,
                symmetric_product(&hc[1], &uc[1], k, &right_updates)?,
            ]);
            Factor::couple(children, &upper, None, 1.)
        }
        _ => unreachable!("PCM layers must use the same spatial partition"),
    }
}

#[derive(Clone, Debug)]
enum Equation {
    Conductor(Factor),
    Integral { single: Factor, interface: Factor },
    Symmetric(Factor),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_children_solve_an_empty_interface() {
        let diagonal = |v| Factor::Leaf(Leaf::new(DMatrix::from_element(1, 1, v)).unwrap());
        let zero = Product {
            u: DMatrix::zeros(1, 0),
            v: DMatrix::zeros(1, 0),
        };
        let factor =
            Factor::couple(Box::new([diagonal(2.), diagonal(4.)]), &zero, None, 1.).unwrap();
        for transpose in [false, true] {
            let mut rhs = DMatrix::from_column_slice(2, 1, &[2., 8.]);
            factor.solve(rhs.as_view_mut(), transpose);
            assert_eq!(rhs.as_slice(), &[1., 2.]);
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct PcmFactor {
    weights: Vec<f64>,
    single: Blocks,
    normal: Option<Blocks>,
    equation: Equation,
    contrast: f64,
    maximum_residual: Arc<AtomicU64>,
    operator_error: f64,
    rhs_error: f64,
}

impl PcmFactor {
    pub fn new(
        points: &[SurfacePoint],
        active: &mut [usize],
        model: PcmModel,
        contrast: f64,
    ) -> SolvationResult<Self> {
        let tol = SOLVE_TOLERANCE / (active.len() as f64);
        let tree = Partition::new(points, active, tol);
        let mut h = Accuracy::default();
        let mut u = Accuracy::default();
        let double = matches!(model, PcmModel::IefPcm | PcmModel::SsVpe);
        let (mut single, mut normal) =
            Blocks::build(&tree, points, active, double, tol, &mut h, &mut u);
        let c = contrast / (2. * PI);
        let equation = match (&mut normal, model) {
            (_, _) if contrast == 0. => {
                Equation::Conductor(Factor::build(&mut single, 1., 0., true)?)
            }
            (Some(u), PcmModel::IefPcm) => Equation::Integral {
                single: Factor::build(&mut single, 1., 0., true)?,
                interface: Factor::build(u, -c, 1., false)?,
            },
            (Some(u), PcmModel::SsVpe) => {
                Equation::Symmetric(symmetric_product(&single, u, 0.5 * c, &[])?)
            }
            _ => Equation::Conductor(Factor::build(&mut single, 1., 0., true)?),
        };
        Ok(Self {
            weights: active.iter().map(|&i| points[i].exposure.sqrt()).collect(),
            single,
            normal,
            equation,
            contrast,
            maximum_residual: Arc::default(),
            operator_error: h.error * (1. + c * u.norm) + c * u.error * (h.norm + h.error),
            rhs_error: c * u.error,
        })
    }

    fn scale(&self, x: &mut DMatrix<f64>, divide: bool) {
        for mut col in x.column_iter_mut() {
            for (v, &w) in col.iter_mut().zip(&self.weights) {
                if divide {
                    *v /= w;
                } else {
                    *v *= w;
                }
            }
        }
    }

    pub fn solve(&self, rhs: &DMatrix<f64>, tr: bool) -> SolvationResult<DMatrix<f64>> {
        let mut b = rhs.clone();
        self.scale(&mut b, !tr);
        let mut x = self.solve_balanced(&b, tr, None)?;
        self.scale(&mut x, tr);
        if !x.iter().all(|v| v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM solution exceeds finite precision".into(),
            ));
        }
        Ok(x)
    }

    fn solve_balanced(
        &self,
        b: &DMatrix<f64>,
        tr: bool,
        source: Option<&DMatrix<f64>>,
    ) -> SolvationResult<DMatrix<f64>> {
        let mut x = b.clone();
        self.apply_factor(&mut x, tr);
        let mut product = self.action(&x, tr);
        let (mut raw, mut upper) = self.residual(b, &x, &product, source);
        // A correction uses the same factor and physical equation. Stop when
        // further corrections fail to reduce the measured residual.
        for _ in 0..f64::MANTISSA_DIGITS {
            if raw <= SOLVE_TOLERANCE || !raw.is_finite() {
                break;
            }
            let mut correction = b - &product;
            self.apply_factor(&mut correction, tr);
            let next = &x + correction;
            product = self.action(&next, tr);
            let (error, bound) = self.residual(b, &next, &product, source);
            if error >= raw || !error.is_finite() {
                break;
            }
            x = next;
            raw = error;
            upper = bound;
        }
        self.maximum_residual
            .fetch_max(upper.to_bits() + 1, Ordering::Relaxed);
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM solution exceeds finite precision".into(),
            ));
        }
        Ok(x)
    }

    fn apply_factor(&self, x: &mut DMatrix<f64>, tr: bool) {
        match &self.equation {
            Equation::Conductor(f) | Equation::Symmetric(f) => f.solve(x.as_view_mut(), tr),
            Equation::Integral { single, interface } => {
                let (first, last) = if tr {
                    (single, interface)
                } else {
                    (interface, single)
                };
                first.solve(x.as_view_mut(), tr);
                last.solve(x.as_view_mut(), tr);
            }
        }
    }

    fn residual(
        &self,
        b: &DMatrix<f64>,
        x: &DMatrix<f64>,
        product: &DMatrix<f64>,
        source: Option<&DMatrix<f64>>,
    ) -> (f64, f64) {
        let mut worst = 0f64;
        let mut physical = 0f64;
        for j in 0..x.ncols() {
            let rhs = b.column(j);
            let y = product.column(j);
            let scale = rhs.amax().max(y.amax());
            if !scale.is_finite() || y.iter().any(|v| !v.is_finite()) {
                return (f64::INFINITY, f64::INFINITY);
            }
            if scale == 0. {
                continue;
            }
            let mut delta = 0.;
            let mut bn = 0.;
            for (&bv, &yv) in rhs.iter().zip(y.iter()) {
                let (br, yr) = (bv / scale, yv / scale);
                delta += (br - yr).powi(2);
                bn += br * br;
            }
            let bound = |error: f64, v: nalgebra::DVectorView<f64>| {
                if error == 0. {
                    return 0.;
                }
                let largest = v.amax();
                if largest == 0. {
                    return 0.;
                }
                v.iter().map(|v| (v / largest).powi(2)).sum::<f64>().sqrt()
                    * (error * (largest / scale))
            };
            let rhs_error = source.map_or(0., |s| bound(self.rhs_error, s.column(j)));
            let error = delta.sqrt();
            let true_bound = error + bound(self.operator_error, x.column(j)) + rhs_error;
            let relative = |error: f64, norm: f64| {
                if error == 0. {
                    0.
                } else if norm > 0. {
                    error / norm
                } else {
                    f64::INFINITY
                }
            };
            worst = worst.max(relative(error, bn.sqrt()));
            physical = physical.max(relative(true_bound, bn.sqrt() - rhs_error));
        }
        (worst, physical)
    }

    pub fn maximum_residual(&self) -> Option<f64> {
        self.maximum_residual
            .load(Ordering::Relaxed)
            .checked_sub(1)
            .map(f64::from_bits)
    }

    fn action(&self, x: &DMatrix<f64>, tr: bool) -> DMatrix<f64> {
        let h = &self.single;
        let c = self.contrast / (2. * PI);
        match &self.equation {
            Equation::Conductor(_) => h.apply(x, false),
            Equation::Integral { .. } if tr => {
                let ux = self.normal.as_ref().unwrap().apply(x, true);
                h.apply(&(x - ux * c), false)
            }
            Equation::Integral { .. } => {
                let hx = h.apply(x, false);
                let uhx = self.normal.as_ref().unwrap().apply(&hx, false);
                hx - uhx * c
            }
            Equation::Symmetric(_) => {
                let u = self.normal.as_ref().unwrap();
                let hx = h.apply(x, false);
                let uhx = u.apply(&hx, false);
                hx - (uhx + h.apply(&u.apply(x, true), false)) * (0.5 * c)
            }
        }
    }

    pub fn apply_layer(&self, kind: u8, x: &DMatrix<f64>, tr: bool) -> DMatrix<f64> {
        let mut input = x.clone();
        self.scale(&mut input, !tr);
        let mut result = match kind {
            0 => self.single.apply(&input, tr),
            _ => self
                .normal
                .as_ref()
                .expect("double layer required")
                .apply(&input, tr ^ (kind == 2)),
        };
        self.scale(&mut result, tr);
        result
    }

    pub fn apply_r(&self, x: &DMatrix<f64>, tr: bool) -> DMatrix<f64> {
        if self.contrast == 0. {
            return DMatrix::zeros(x.nrows(), x.ncols());
        }
        let mut input = x.clone();
        self.scale(&mut input, false);
        let mut result = if let Some(u) = &self.normal {
            u.apply(&input, tr) * (self.contrast / (2. * PI)) - input * self.contrast
        } else {
            input * (-self.contrast)
        };
        self.scale(&mut result, false);
        result
    }

    pub fn potential_response(&self, source: &DMatrix<f64>) -> SolvationResult<DMatrix<f64>> {
        if self.contrast == 0. {
            self.maximum_residual.fetch_max(1, Ordering::Relaxed);
            return Ok(DMatrix::zeros(source.nrows(), source.ncols()));
        }
        let mut v = source.clone();
        self.scale(&mut v, false);
        let rhs = if let Some(u) = &self.normal {
            (u.apply(&v, false) * (1. / (2. * PI)) - &v) * self.contrast
        } else {
            &v * (-self.contrast)
        };
        let mut x = self.solve_balanced(&rhs, false, Some(&v))?;
        self.scale(&mut x, false);
        if x.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM reaction exceeds finite precision".into(),
            ));
        }
        Ok(x)
    }

    pub fn symmetric_source_response(
        &self,
        mut source: DMatrix<f64>,
        contrast: f64,
        rows: usize,
    ) -> SolvationResult<DMatrix<f64>> {
        self.scale(&mut source, false);
        let x = self.solve_balanced(&source, false, None)?;
        let mut result = source.columns(0, rows).tr_mul(&x);
        result *= -contrast;
        for j in 0..rows {
            for i in 0..j {
                result[(i, j)] = result[(j, i)];
            }
        }
        if result.iter().any(|v| !v.is_finite()) {
            return Err(SolvationError::ConvergenceFailed(
                "PCM response exceeds finite precision".into(),
            ));
        }
        Ok(result)
    }

    pub fn elements(&self) -> usize {
        self.single.elements()
            + self.normal.as_ref().map_or(0, Blocks::elements)
            + self.weights.len()
            + match &self.equation {
                Equation::Conductor(f) | Equation::Symmetric(f) => f.elements(),
                Equation::Integral { single, interface } => {
                    single.elements() + interface.elements()
                }
            }
    }
}
