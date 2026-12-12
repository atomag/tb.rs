//! Gaussian EEQ matrix and its first derivatives for neutral chains and slabs.
//! All distances use bohr. Cell columns span the periodic subspace.
use super::{get_eeq_rad, DMatrix, Matrix3, PeriodicBoundary, Structure, Vector3, PI};

pub(super) struct Response {
    // Slabs store a Cartesian gradient and the three in-plane strain terms.
    // Chains need only axial gradient, radial factor and axial strain.
    pairs: Vec<Vector3<f64>>,
    tangent: Vec<Vector3<f64>>,
    open: Vec<Vector3<f64>>,
    a: Vector3<f64>,
    b: Vector3<f64>,
}

impl Response {
    pub(super) fn contract(
        &self,
        q: &[f64],
        z: &[f64],
        gradient: &mut [Vector3<f64>],
        virial: &mut Matrix3<f64>,
        stress: bool,
    ) {
        let (a, b) = (self.a, self.b);
        let chain = self.tangent.is_empty();
        let mut in_plane = Vector3::<f64>::zeros();
        let mut index = 0;
        for j in 0..q.len() {
            for i in 0..=j {
                let p = self.pairs[index];
                let rho = self.open[j] - self.open[i];
                let grad = if chain { p.x * a + p.y * rho } else { p };
                let w = if i == j {
                    -q[i] * z[i]
                } else {
                    -(q[i] * z[j] + q[j] * z[i])
                };
                if i != j {
                    gradient[j] += w * grad;
                    gradient[i] -= w * grad;
                }
                if stress {
                    let parallel = if chain {
                        in_plane.x += w * p.z;
                        p.x * a
                    } else {
                        in_plane += w * self.tangent[index];
                        a.dot(&grad) * a + b.dot(&grad) * b
                    };
                    // For an open direction n, strain*n = grad*(rho·n).
                    // Symmetry fixes the other off-diagonal block.
                    *virial += w * (grad * rho.transpose() + rho * parallel.transpose());
                }
                index += 1;
            }
        }
        if stress {
            *virial += a * (in_plane.x * a + in_plane.y * b).transpose()
                + b * (in_plane.y * a + in_plane.z * b).transpose();
        }
    }
}

const GL16: [(f64, f64); 8] = [
    (0.09501250983763744, 0.1894506104550685),
    (0.2816035507792589, 0.1826034150449236),
    (0.4580167776572274, 0.16915651939500254),
    (0.6178762444026438, 0.14959598881657673),
    (0.755404408355003, 0.12462897125553387),
    (0.8656312023878318, 0.09515851168249278),
    (0.9445750230732326, 0.06225352393864789),
    (0.9894009349916499, 0.027152459411754095),
];

// Integral of (exp(-t² rho²) - 1)/t from 0 to alpha. The subtraction
// fixes the constant gauge on the neutral subspace. Use dyadic panels
// where t |rho| exceeds one. The slope is the derivative divided by |rho|.
fn chain_zero(alpha: f64, rho2: f64) -> (f64, f64) {
    let x = alpha * alpha * rho2;
    if x == 0. {
        return (0., -alpha * alpha);
    }
    let slope = (-x).exp_m1() / rho2;
    if x >= 36. {
        // The omitted E1 term is below exp(-36)/36.
        return (-0.5 * (0.5772156649015329 + x.ln()), slope);
    }
    let mut hi = alpha;
    let mut value = 0.;
    loop {
        let lo = if hi * hi * rho2 > 1. { 0.5 * hi } else { 0. };
        let half = 0.5 * (hi - lo);
        for (node, weight) in GL16 {
            for t in [lo + half * (1. - node), lo + half * (1. + node)] {
                value += half * weight * (-rho2 * t * t).exp_m1() / t;
            }
        }
        if lo == 0. {
            return (value, slope);
        }
        hi = lo;
    }
}

fn products(u: f64, v: f64) -> Vector3<f64> {
    Vector3::new(u * u, u * v, v * v)
}

pub(super) fn fill(s: &Structure, matrix: &mut DMatrix<f64>) -> Option<Response> {
    let cell = s.lattice.as_ref()?.vectors;
    let chain = s.periodic == PeriodicBoundary::Chain;
    let measure = cell.determinant().abs();
    let a = cell.column(0).normalize();
    let normal = cell.column(2).into_owned();
    let b = normal.cross(&a);
    let radii: Vec<_> = s
        .elements
        .iter()
        .map(|e| get_eeq_rad(e.atomic_number()))
        .collect();
    let widest = radii.iter().copied().fold(0., f64::max);
    let tail = (-1e-15_f64.ln()).sqrt();
    // The first chain mode satisfies exp(-G²/(4 alpha²)) <= 1e-15.
    let split = if chain {
        PI / (tail * cell.column(0).norm())
    } else {
        (PI / measure).sqrt()
    };
    let alpha = split.min(1. / (2_f64.sqrt() * widest));
    let rc = tail / alpha;
    if !measure.is_finite() || measure <= 0. || !rc.is_finite() || alpha <= 0. {
        return None;
    }
    let prefactor = (if chain { 2. } else { 2. * PI.sqrt() }) / measure;
    let images = mctc::lattice::lattice_translations_for_cutoff(s, rc).ok()?;
    let mut modes = Vec::new();
    if !chain {
        let dual = 2. * PI * cell.try_inverse()?.transpose();
        let kc = 2. * alpha * tail;
        let bound = |i| (cell.column(i).norm() * kc / (2. * PI)).ceil() as i32;
        let kmax = bound(1);
        for h in 0..=bound(0) {
            for k in -kmax..=kmax {
                if h == 0 && k <= 0 {
                    continue;
                }
                let g = dual * Vector3::new(f64::from(h), f64::from(k), 0.);
                let norm = g.norm();
                if norm < kc {
                    modes.push((g, norm, products(a.dot(&g), b.dot(&g))));
                }
            }
        }
    }
    let count = s.natoms * (s.natoms + 1) / 2;
    let mut response = Response {
        a,
        b,
        pairs: Vec::with_capacity(count),
        tangent: Vec::with_capacity(if chain { 0 } else { count }),
        open: s
            .positions
            .iter()
            .map(|p| {
                let r = *p - s.positions[0];
                if chain {
                    r - a.dot(&r) * a
                } else {
                    normal.dot(&r) * normal
                }
            })
            .collect(),
    };
    for j in 0..s.natoms {
        for i in 0..=j {
            let r = s.positions[j] - s.positions[i];
            let rho = response.open[j] - response.open[i];
            let rho2 = rho.norm_squared();
            if !rho2.is_finite() {
                return None;
            }
            let gamma = 1. / radii[i].hypot(radii[j]);
            let mut grad = Vector3::<f64>::zeros();
            let mut tangent = Vector3::<f64>::zeros();
            let mut direct = 0.;
            for &shift in &images {
                let v = r + Vector3::from(shift);
                let r2 = v.norm_squared();
                if r2 > rc * rc || r2 < 1e-24 {
                    continue;
                }
                let radius = r2.sqrt();
                let ar = alpha * radius;
                let gr = gamma * radius;
                let (short, derivative) = if gr < tail {
                    (libm::erfc(gr), gamma * (-gr * gr).exp())
                } else {
                    (0., 0.)
                };
                let value = (libm::erfc(ar) - short) / radius;
                let slope = (2. / PI.sqrt() * (derivative - alpha * (-ar * ar).exp()) - value) / r2;
                direct += value;
                let u = v.dot(&a);
                if chain {
                    grad += slope * Vector3::new(u, 1., u * u);
                } else {
                    grad += slope * v;
                    tangent += slope * products(u, v.dot(&b));
                }
            }
            if i == j {
                direct -= 2. * alpha / PI.sqrt();
            }
            let scalar = if chain {
                let (value, slope) = chain_zero(alpha, rho2);
                grad.y += prefactor * slope;
                grad.z -= prefactor * value;
                prefactor * value
            } else {
                let z = normal.dot(&r);
                let y = alpha * z;
                let erf = libm::erf(y);
                let mut sum = prefactor * (-(-y * y).exp_m1() / alpha - PI.sqrt() * z * erf);
                grad -= prefactor * PI.sqrt() * erf * normal;
                for &(g, norm, gg) in &modes {
                    let p = norm / (2. * alpha);
                    // The growing exponential times erfc(p+|y|) is at most
                    // exp(-p²-y²) <= exp(-2p|y|). Avoid overflow at large z.
                    let term = |y: f64| {
                        let x = 2. * p * y;
                        if x > 64. {
                            0.
                        } else {
                            x.exp() * libm::erfc(p + y)
                        }
                    };
                    let plus = term(y);
                    let minus = term(-y);
                    let value = prefactor * PI.sqrt() * (plus + minus) / norm;
                    let dz = prefactor * PI.sqrt() * (plus - minus);
                    let reciprocal = (value - z * dz
                        + 2. * prefactor * (-p * p - y * y).exp() / alpha)
                        / (norm * norm);
                    let (sin, cos) = g.dot(&r).sin_cos();
                    sum += cos * value;
                    grad += cos * dz * normal - sin * value * g;
                    tangent += cos * reciprocal * gg;
                }
                tangent -= Vector3::new(sum, 0., sum);
                response.tangent.push(tangent);
                sum
            };
            matrix[(i, j)] += direct + scalar;
            matrix[(j, i)] = matrix[(i, j)];
            response.pairs.push(grad);
        }
    }
    Some(response)
}

#[test]
fn neutral_pair_matches_direct_gaussian_lattice_sum() {
    use crate::{Element, Lattice, Point3};
    use std::ops::AddAssign;
    // For two identical sites, q = (+1,-1) projects out the additive constant.
    // The direct energy per cell is Σ_T [K(T) - K(T+r)], omitting T=0 self.
    let r = Vector3::new(1.7, -0.4, 2.2);
    let cell = Matrix3::new(7., 1., 0., 0., 8., 0., 0., 0., 0.);
    let gamma = 1. / (2_f64.sqrt() * get_eeq_rad(1));
    for boundary in [PeriodicBoundary::Chain, PeriodicBoundary::Slab] {
        let s = Structure::new(
            vec![Element::Hydrogen; 2],
            vec![Point3::origin(), Point3::from(r)],
        )
        .unwrap()
        .with_lattice(Lattice::new(cell), boundary);
        let s = crate::canonical_structure(&s).unwrap();
        let mut matrix = DMatrix::zeros(2, 2);
        let response = fill(&s, &mut matrix).unwrap();
        let mut grad = [Vector3::zeros(); 2];
        let mut strain = Matrix3::zeros();
        response.contract(&[1., -1.], &[-0.5, 0.5], &mut grad, &mut strain, true);
        let energy = matrix[(0, 0)] - matrix[(0, 1)];
        let direct = |n: i32| {
            let mut out = nalgebra::SVector::<f64, 13>::zeros();
            let limit = if boundary == PeriodicBoundary::Chain {
                0
            } else {
                n
            };
            for a in -n..=n {
                for b in -limit..=limit {
                    let t = cell * Vector3::new(a as f64, b as f64, 0.);
                    for (v, sign) in [(t, 1.), (t + r, -1.)] {
                        let radius = v.norm();
                        if radius == 0. {
                            continue;
                        }
                        let u = gamma * radius;
                        let value = sign * libm::erf(u) / radius;
                        let force = (sign * 2. * gamma / PI.sqrt() * (-u * u).exp() - value) * v
                            / radius.powi(2);
                        out[0] += value;
                        if sign < 0. {
                            out.fixed_rows_mut::<3>(1).add_assign(&force);
                        }
                        out.fixed_rows_mut::<9>(4).add_assign(
                            &(force * v.transpose())
                                .reshape_generic(nalgebra::Const::<9>, nalgebra::Const::<1>),
                        );
                    }
                }
            }
            out
        };
        // Symmetric shells cancel odd multipoles. Tripling n+1/2 allows
        // elimination of the two leading tail powers, R^(d-3) and R^(d-5).
        let p = if boundary == PeriodicBoundary::Chain {
            2
        } else {
            1
        };
        let extrapolate = |a: nalgebra::SVector<f64, 13>, b: nalgebra::SVector<f64, 13>, p| {
            b + (b - a) / (3_f64.powi(p) - 1.)
        };
        let [a, b, c] = [8, 25, 76].map(direct);
        let reference: nalgebra::SVector<f64, 13> =
            extrapolate(extrapolate(a, b, p), extrapolate(b, c, p), p + 2);
        for (x, y) in std::iter::once(&energy)
            .chain(grad[1].iter())
            .chain(strain.iter())
            .zip(reference.iter())
        {
            assert!((x - y).abs() < 2e-9, "{boundary:?} {x} vs {y}");
        }
    }
}
