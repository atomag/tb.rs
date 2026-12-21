//! Molecular single-point Hessians with an aligned Gaussian restraint.
use crate::{Error, Result};
use nalgebra::{Matrix3, Matrix4, Point3, Quaternion, UnitQuaternion, Vector3};
use ndarray::Array2;

const ANGSTROM: f64 = 0.529_177_210_92;

/// Cartesian Hessian at the final SPH geometry, before frequency corrections.
pub struct SphResult {
    /// Unweighted atom-major Cartesian matrix in Hartree/bohr².
    pub hessian: Array2<f64>,
    /// Achieved aligned displacement in Å.
    pub rmsd: f64,
    /// Gaussian amplitude in Hartree (zero if no restraint was needed).
    pub kpush: f64,
}

#[derive(Clone, Copy)]
/// Gaussian restraint for a single relaxation trial. Coordinates use bohr.
pub struct Bias<'a> {
    reference: &'a [Point3<f64>],
    k: f64,
}

struct Alignment {
    x: Vec<Vector3<f64>>,
    y: Vec<Vector3<f64>>,
    d: f64,
}

fn centered(p: &[Point3<f64>]) -> Vec<Vector3<f64>> {
    let center = p.iter().map(|r| r.coords).sum::<Vector3<f64>>() / p.len() as f64;
    p.iter().map(|r| r.coords - center).collect()
}

impl Bias<'_> {
    fn align(&self, points: &[Point3<f64>]) -> Alignment {
        let x = centered(points);
        let mut y = centered(self.reference);
        // Maximize sum x.R(q)y over unit quaternions (scalar first).
        let mut m = Matrix4::zeros();
        for (a, b) in x.iter().zip(&y) {
            let c = b.cross(a);
            m[(0, 0)] += a.dot(b);
            for i in 0..3 {
                m[(0, i + 1)] += c[i];
                m[(i + 1, 0)] += c[i];
                for j in 0..3 {
                    m[(i + 1, j + 1)] +=
                        a[i] * b[j] + b[i] * a[j] - if i == j { a.dot(b) } else { 0.0 };
                }
            }
        }
        if m.norm_squared() > 0.0 {
            let eig = m.symmetric_eigen();
            let q = eig.eigenvectors.column(eig.eigenvalues.imax());
            let rotation = UnitQuaternion::new_normalize(Quaternion::new(q[0], q[1], q[2], q[3]));
            for b in &mut y {
                *b = rotation * *b;
            }
        }
        let d = x
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b).norm_squared())
            .sum::<f64>()
            / x.len() as f64;
        Alignment { x, y, d }
    }

    /// Amplitude in Hartree, zero for the initial unrestrained trial.
    pub fn kpush(&self) -> f64 {
        self.k
    }

    /// Evaluate just the energy in Hartree during a line search.
    pub fn energy(&self, points: &[Point3<f64>]) -> f64 {
        assert_eq!(points.len(), self.reference.len());
        if self.k == 0.0 {
            return 0.0;
        }
        self.k * (-self.align(points).d).exp()
    }

    /// Evaluate energy in Hartree and accumulate into an N × 3 gradient in Hartree/bohr.
    pub fn add_gradient(&self, points: &[Point3<f64>], gradient: &mut Array2<f64>) -> f64 {
        assert_eq!(points.len(), self.reference.len());
        assert_eq!(gradient.dim(), (points.len(), 3));
        if self.k == 0.0 {
            return 0.0;
        }
        let Alignment { x, y, d } = self.align(points);
        let v = self.k * (-d).exp();
        for (i, (a, b)) in x.iter().zip(&y).enumerate() {
            for j in 0..3 {
                gradient[[i, j]] -= v * 2.0 / x.len() as f64 * (a[j] - b[j]);
            }
        }
        v
    }
}

impl Alignment {
    // See scripts/derive_sph.py. Eliminate the three rotation variables from
    // the joint Hessian; a linear reference has a redundant axial rotation.
    fn add_hessian(&self, k: f64, h: &mut Array2<f64>) -> Result<()> {
        if k == 0.0 {
            return Ok(());
        }
        let n = self.x.len() as f64;
        let v = k * (-self.d).exp();
        let mut a = Matrix3::zeros();
        let mut b = Vec::new();
        let mut g = Vec::new();
        for (x, y) in self.x.iter().zip(&self.y) {
            a += Matrix3::identity() * x.dot(y) - (x * y.transpose() + y * x.transpose()) * 0.5;
            b.push(y.cross_matrix());
            g.push((x - y) * (2.0 / n));
        }
        let tol = a.norm() * 1e-12;
        let inv = a
            .pseudo_inverse(tol)
            .map_err(|e| Error::Numerical(e.into()))?;
        for i in 0..b.len() {
            let left = b[i] * inv;
            for j in 0..b.len() {
                let p = if i == j { 1.0 } else { 0.0 } - 1.0 / n;
                let dd = (Matrix3::identity() * p - left * b[j].transpose()) * (2.0 / n);
                let block = (g[i] * g[j].transpose() - dd) * v;
                for r in 0..3 {
                    for c in 0..3 {
                        h[[3 * i + r, 3 * j + c]] += block[(r, c)];
                    }
                }
            }
        }
        Ok(())
    }
}

/// Restart each relaxation from the original molecule, varying the restraint
/// to approach the requested RMSD in Å. The relaxation callback returns
/// optimized Cartesian positions in bohr. Evaluate the physical Hessian
/// only once at the returned geometry and add it to the returned restraint matrix.
pub fn relax_with_restraint<E: From<Error>>(
    original: &[Point3<f64>],
    target: f64,
    mut relax: impl FnMut(Bias<'_>) -> std::result::Result<Vec<Point3<f64>>, E>,
) -> std::result::Result<(Vec<Point3<f64>>, SphResult), E> {
    if original.is_empty() || !target.is_finite() || target <= 0.0 {
        return Err(Error::InvalidInput(
            "SPH requires atoms and positive finite target RMSD in Å".into(),
        )
        .into());
    }
    let mut bias = Bias {
        reference: original,
        k: 0.0,
    };
    // xTB getkopt.f90: first do a free relaxation, then bisect from the
    // original structure for at most ten biased relaxations.
    let mut lo = 0.0;
    let mut hi = 0.005 * original.len() as f64 / (target + 0.01);
    for trial in 0..=10 {
        let geometry = relax(bias)?;
        if geometry.len() != original.len()
            || geometry.iter().any(|p| !p.iter().all(|v| v.is_finite()))
        {
            return Err(Error::Numerical("invalid relaxed SPH geometry".into()).into());
        }
        let alignment = bias.align(&geometry);
        let rmsd = alignment.d.sqrt() * ANGSTROM;
        if (trial == 0 && rmsd <= target)
            || (trial > 0 && (rmsd - target).abs() < 0.001)
            || trial == 10
        {
            let mut hessian = Array2::zeros((3 * geometry.len(), 3 * geometry.len()));
            alignment.add_hessian(bias.k, &mut hessian)?;
            return Ok((
                geometry,
                SphResult {
                    hessian,
                    rmsd,
                    kpush: bias.k,
                },
            ));
        }
        if rmsd > target {
            lo = -bias.k;
        } else {
            hi = -bias.k;
        }
        bias.k = -0.5 * (lo + hi);
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(reference: &[Point3<f64>], points: &[Point3<f64>]) {
        let bias = Bias {
            reference,
            k: -0.13,
        };
        let n = points.len();
        let mut gradient = Array2::zeros((n, 3));
        bias.add_gradient(points, &mut gradient);
        let mut h = Array2::zeros((3 * n, 3 * n));
        bias.align(points).add_hessian(bias.k, &mut h).unwrap();
        let step = 1e-5;
        for i in 0..3 * n {
            let sample = |dx| {
                let mut p = points.to_vec();
                p[i / 3][i % 3] += dx;
                let mut g = Array2::zeros((n, 3));
                (bias.add_gradient(&p, &mut g), g)
            };
            let (ep, gp) = sample(step);
            let (em, gm) = sample(-step);
            assert!(((ep - em) / (2.0 * step) - gradient[[i / 3, i % 3]]).abs() < 1e-9);
            for j in 0..3 * n {
                let dg = (gp[[j / 3, j % 3]] - gm[[j / 3, j % 3]]) / (2.0 * step);
                assert!(
                    (h[[i, j]] - dg).abs() < 1e-8,
                    "{i} {j}: {} vs {dg}",
                    h[[i, j]]
                );
            }
        }
    }

    #[test]
    fn rotated_translated_and_distorted() {
        let p = [
            Point3::origin(),
            Point3::new(1., 0., 0.),
            Point3::new(0., 2., 0.),
            Point3::new(0., 0., 3.),
        ];
        let mut q = p.map(|r| Point3::new(r.z + 2., r.x - 1., r.y + 3.));
        let bias = Bias {
            reference: &p,
            k: -0.1,
        };
        assert!(bias.align(&q).d < 1e-24);
        check(&p, &q);
        q[0].x += 0.3;
        q[1].y -= 0.2;
        check(&p, &q);
    }

    #[test]
    fn axial_rotation_is_redundant() {
        let p = [
            Point3::new(-1., 0., 0.),
            Point3::origin(),
            Point3::new(1., 0., 0.),
        ];
        check(&p, &p);
    }
}
