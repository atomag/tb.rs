//! Molecular single-point Hessians with an aligned Gaussian restraint.
use super::*;
use nalgebra::{Matrix4, Quaternion, UnitQuaternion};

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
pub(super) struct Bias<'a> {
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

    pub(super) fn add_gradient(&self, points: &[Point3<f64>], gradient: &mut Array2<f64>) -> f64 {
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

pub(crate) fn optimize<S: PreparedXtbSystem>(
    system: &S,
    original: &Structure,
    options: ScfOptions,
    target: f64,
) -> Result<(Structure, SphResult)> {
    if original.periodic != PeriodicBoundary::None
        || original.positions.is_empty()
        || !target.is_finite()
        || target <= 0.0
    {
        return Err(Error::InvalidInput(
            "SPH requires a nonempty molecule and positive finite target RMSD in Å".into(),
        ));
    }
    let settings = OptimizationSettings {
        accuracy: options,
        optimize_cell: false,
        // Resolve soft intermolecular motions before comparing RMSDs.
        force_rms_tolerance: 1e-5,
        force_max_tolerance: 2e-5,
        ..Default::default()
    };
    let mut bias = Bias {
        reference: &original.positions,
        k: 0.0,
    };
    // xTB getkopt.f90: first do a free relaxation, then bisect from the
    // original structure for at most ten biased relaxations.
    let mut lo = 0.0;
    let mut hi = 0.005 * original.positions.len() as f64 / (target + 0.01);
    for trial in 0..=10 {
        let mut geometry = original.clone();
        let result = xtb_optimize_with_calculator_factory(
            &mut geometry,
            &settings,
            (trial > 0).then_some(bias),
            |s| system.rebuild(s),
        )?;
        if !result.converged {
            return Err(Error::Convergence(format!(
                "SPH optimization {trial} failed at kpush={}",
                bias.k
            )));
        }
        let alignment = bias.align(&geometry.positions);
        let rmsd = alignment.d.sqrt() * ANGSTROM;
        if (trial == 0 && rmsd <= target)
            || (trial > 0 && (rmsd - target).abs() < 0.001)
            || trial == 10
        {
            let mut hessian =
                Array2::zeros((3 * geometry.positions.len(), 3 * geometry.positions.len()));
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
