//! Error certificates for rectangular Gaussian surface blocks.
use super::{Accuracy, Layer, Partition};
use crate::{dual::Jet, SurfacePoint};
use nalgebra::{DMatrix, DMatrixView};
use std::ops::Range;

pub(super) struct Region {
    range: Range<usize>,
    center: [f64; 3],
    radius: f64,
    min_exponent: f64,
    max_exponent: f64,
    max_area: f64,
    children: Option<Box<[Region; 2]>>,
}

impl Region {
    pub fn new(points: &[SurfacePoint], ids: &[usize], tree: &Partition, start: usize) -> Self {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut min_exponent = f64::INFINITY;
        let mut max_exponent = 0f64;
        let mut max_area = 0f64;
        for &i in ids {
            let p = &points[i];
            for a in 0..3 {
                lo[a] = lo[a].min(p.center[a]);
                hi[a] = hi[a].max(p.center[a]);
            }
            min_exponent = min_exponent.min(p.exponent);
            max_exponent = max_exponent.max(p.exponent);
            max_area = max_area.max(p.area);
        }
        let center = std::array::from_fn(|a| 0.5 * lo[a] + 0.5 * hi[a]);
        let radius = (0..3)
            .map(|a| (hi[a] - center[a]).powi(2))
            .sum::<f64>()
            .sqrt();
        let children = match tree {
            Partition::Leaf => None,
            Partition::Branch(parts) => {
                let l = ids.len() / 2;
                Some(Box::new([
                    Self::new(points, &ids[..l], &parts[0], start),
                    Self::new(points, &ids[l..], &parts[1], start + l),
                ]))
            }
        };
        Self {
            range: start..start + ids.len(),
            center,
            radius,
            min_exponent,
            max_exponent,
            max_area,
            children,
        }
    }
}

pub(super) struct Certificate<'a> {
    pub points: &'a [SurfacePoint],
    pub rows: &'a [usize],
    pub columns: &'a [usize],
    pub layer: Layer,
    pub u: DMatrixView<'a, f64>,
    pub v: DMatrixView<'a, f64>,
    pub used_rows: &'a [bool],
    pub used_columns: &'a [bool],
    pub absolute_tolerance: f64,
    pub accuracy: Accuracy,
    pub missed: Option<usize>,
    pub worst: f64,
}

impl Certificate<'_> {
    pub fn check(&mut self, a: &Region, b: &Region) {
        let (n, m, r) = (a.range.len(), b.range.len(), self.u.ncols());
        let direct = n as f64 * m as f64 * (2 * r + 1) as f64;
        // Cheap direct rectangles also bound the smallest useful QR certificate.
        if 2. * ((n + m) as f64) * ((r + 1) as f64).powi(2) < direct {
            if self.far(a, b, direct) {
                return;
            }
            let row_children = a.children.as_deref();
            let col_children = b.children.as_deref();
            if row_children.is_some() && (col_children.is_none() || a.radius >= b.radius) {
                for child in row_children.unwrap() {
                    self.check(child, b);
                }
                return;
            }
            if let Some(children) = col_children {
                for child in children {
                    self.check(a, child);
                }
                return;
            }
        }
        let u = self.u.rows(a.range.start, n);
        let width = m.isqrt().max(1);
        for j in b.range.clone().step_by(width) {
            let count = width.min(b.range.end - j);
            let mut tile = DMatrix::from_fn(n, count, |i, k| {
                self.layer.entry(
                    &self.points[self.rows[a.range.start + i]],
                    &self.points[self.columns[j + k]],
                    false,
                )
            });
            self.accuracy.norm = self.accuracy.norm.hypot(tile.norm());
            if r > 0 {
                tile.gemm(-1., &u, &self.v.rows(j, count).transpose(), 1.);
            }
            self.accuracy.error = self.accuracy.error.hypot(tile.norm());
            for (k, col) in tile.column_iter().enumerate() {
                if self.used_columns[j + k] {
                    continue;
                }
                for (i, &v) in col.iter().enumerate() {
                    if !self.used_rows[a.range.start + i] && v.abs() > self.worst {
                        self.worst = v.abs();
                        self.missed = Some(a.range.start + i);
                    }
                }
            }
        }
    }

    fn far(&mut self, a: &Region, b: &Region, direct: f64) -> bool {
        let center_distance = (0..3)
            .map(|k| (a.center[k] - b.center[k]).powi(2))
            .sum::<f64>()
            .sqrt();
        let distance = center_distance - a.radius;
        let gap = distance - b.radius;
        if gap <= 0. || self.absolute_tolerance <= 0. {
            return false;
        }
        let alpha = a.min_exponent * (b.min_exponent / a.min_exponent.hypot(b.min_exponent));
        let decay = (-(alpha * gap).powi(2)).exp();
        let normal = self.layer == Layer::Normal;
        let gaussian = if normal {
            b.max_area
                * decay
                * (1.
                    + 2. / std::f64::consts::PI.sqrt()
                        * a.max_exponent.min(b.max_exponent)
                        * (center_distance + a.radius + b.radius))
                / gap.powi(2)
        } else {
            decay / gap
        };
        if gaussian >= self.absolute_tolerance {
            return false;
        }
        let ratio = b.radius / distance;
        let inv = (1. - ratio).recip();
        let (n, m) = (a.range.len(), b.range.len());
        let mut order = 0;
        let (rank, tail) = loop {
            let p = order as f64;
            let rank = (order + 1) * (order + 1);
            let width = (self.u.ncols() + rank) as f64;
            if 2. * ((n + m) as f64) * width * width >= direct {
                return false;
            }
            let tail = if normal {
                b.max_area * ratio.powi(order as i32) / distance.powi(2)
                    * ((p + 2.).powi(2) * inv
                        + 2. * (p + 2.) * ratio * inv.powi(2)
                        + ratio * (1. + ratio) * inv.powi(3))
            } else {
                ratio.powi(order as i32 + 1) * inv / distance
            };
            if tail + gaussian <= self.absolute_tolerance {
                break (rank, tail + gaussian);
            }
            order += 1;
        };
        // P_l(t·s) = sum_m Y_lm(t) Y_lm(s) for these real normalized harmonics.
        // Scale the source and target oppositely. Both radial ratios stay at most one.
        let scale = if b.radius > 0. { b.radius } else { distance };
        let sampled = self.u.ncols();
        let mut left = DMatrix::zeros(n, sampled + rank);
        let mut right = DMatrix::zeros(m, sampled + rank);
        left.columns_mut(0, sampled)
            .copy_from(&self.u.rows(a.range.start, n));
        right
            .columns_mut(0, sampled)
            .copy_from(&self.v.rows(b.range.start, m));
        for (i, &full) in self.rows[a.range.clone()].iter().enumerate() {
            let delta =
                std::array::from_fn::<_, 3, _>(|k| self.points[full].center[k] - b.center[k]);
            let r2 = delta.iter().map(|v| v * v).sum::<f64>();
            let inverse = r2.sqrt().recip();
            let t = delta.map(|x| Jet::from(x * scale / r2));
            solid(t, order, |j, y| left[(i, sampled + j)] = inverse * y.v);
        }
        for (j, &full) in self.columns[b.range.clone()].iter().enumerate() {
            let point = &self.points[full];
            let s = std::array::from_fn(|k| Jet {
                v: (point.center[k] - b.center[k]) / scale,
                a: point.normal[k] / scale,
                b: 0.,
                ab: 0.,
            });
            solid(s, order, |i, y| {
                right[(j, sampled + i)] = if normal { -point.area * y.a } else { -y.v }
            });
        }
        // ||XYᵀ||_F = ||Y Rᵀ||_F for X = QR. The difference is formed
        // before its norm, so a small error survives cancellation of the two operators.
        let triangular = left.qr().unpack_r();
        let absolute =
            (right * triangular.transpose()).norm() + tail * ((n as f64) * (m as f64)).sqrt();
        if absolute > self.absolute_tolerance * ((n as f64) * (m as f64)).sqrt() {
            return false;
        }
        self.accuracy.error = self.accuracy.error.hypot(absolute);
        let maximum = if normal {
            b.max_area / gap.powi(2)
        } else {
            gap.recip()
        };
        self.accuracy.norm = self
            .accuracy
            .norm
            .hypot(maximum * ((n as f64) * (m as f64)).sqrt());
        true
    }
}

/// Regular real solid harmonics and a source-direction derivative.
fn solid(r: [Jet; 3], order: usize, mut store: impl FnMut(usize, Jet)) {
    let r2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
    let mut diag = [Jet::from(1.), Jet::from(0.)];
    for m in 0..=order {
        for (sector, &start) in diag.iter().enumerate().take(if m == 0 { 1 } else { 2 }) {
            let mut current = start;
            let mut previous = Jet::from(0.);
            for l in m..=order {
                let center = l * l + l;
                store(if sector == 0 { center + m } else { center - m }, current);
                let denom = (((l + 1) * (l + 1) - m * m) as f64).sqrt();
                let next = (r[2] * current * ((2 * l + 1) as f64)
                    - r2 * previous * (((l * l - m * m) as f64).sqrt()))
                    / denom;
                previous = current;
                current = next;
            }
        }
        let f = if m == 0 {
            -1.
        } else {
            -(((2 * m + 1) as f64) / ((2 * m + 2) as f64)).sqrt()
        };
        diag = [
            (r[0] * diag[0] - r[1] * diag[1]) * f,
            (r[1] * diag[0] + r[0] * diag[1]) * f,
        ];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CavitySettings, SmoothCavity, Sphere};

    #[test]
    fn separated_blocks_bound_coulomb_and_normal_errors() {
        let cavity = SmoothCavity::new(
            vec![
                Sphere {
                    center: [0.; 3],
                    radius: 2.,
                },
                Sphere {
                    center: [300., 80., -30.],
                    radius: 1.5,
                },
            ],
            CavitySettings::lebedev(26).unwrap(),
        )
        .unwrap();
        let points = cavity.points();
        let n = points.len() / 2;
        let rows: Vec<_> = (0..n).collect();
        let cols: Vec<_> = (n..2 * n).collect();
        let left = Region::new(points, &rows, &Partition::Leaf, 0);
        let right = Region::new(points, &cols, &Partition::Leaf, 0);
        for layer in [Layer::Coulomb, Layer::Normal] {
            let original = DMatrix::from_fn(n, n, |i, j| {
                layer.entry(&points[rows[i]], &points[cols[j]], false)
            });
            let perturbation = original.norm() * 1e-12 / (n as f64);
            let u = original.add_scalar(perturbation);
            let v = DMatrix::identity(n, n);
            let unused = vec![false; n];
            let mut cert = Certificate {
                points,
                rows: &rows,
                columns: &cols,
                layer,
                u: u.as_view(),
                v: v.as_view(),
                used_rows: &unused,
                used_columns: &unused,
                absolute_tolerance: perturbation * 100.,
                accuracy: Accuracy::default(),
                missed: None,
                worst: 0.,
            };
            assert!(cert.far(&left, &right, f64::INFINITY));
            assert!(cert.accuracy.error >= (u - original).norm());
        }
    }
}
