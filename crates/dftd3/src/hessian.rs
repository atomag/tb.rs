//! Analytic BJ force constants in hartree per squared bohr.
//! Derivatives hold the hard-cutoff neighbor list fixed. At a cutoff crossing,
//! the full truncated energy has no two-sided second derivative.

use super::{atm, geometry, D3Cutoff, D3Dispersion, D3Parameters, Error, Result};
use mctc::hyperdual::HyperDual;
use mctc::io::Structure;
use nalgebra::{Complex, Vector3};
use ndarray::{Array2, Array4, LinalgScalar};
use std::f64::consts::TAU;
use std::ops::{AddAssign, Mul};

#[cfg(test)]
mod tests;

trait Scalar: LinalgScalar + AddAssign + Mul<f64, Output = Self> {
    fn phase(angle: f64) -> Self;
    fn conjugate(self) -> Self;
}
impl Scalar for f64 {
    fn phase(_: f64) -> Self {
        1.0
    }
    fn conjugate(self) -> Self {
        self
    }
}
impl Scalar for Complex<f64> {
    fn phase(angle: f64) -> Self {
        Self::from_polar(1.0, angle)
    }
    fn conjugate(self) -> Self {
        self.conj()
    }
}

#[derive(Clone, Copy)]
struct Site<T> {
    atom: usize,
    phase: T,
}

#[derive(Clone, Copy)]
struct Edge {
    length: f64,
    unit: [f64; 3],
}

impl Edge {
    fn new(vector: Vector3<f64>, squared: f64) -> Self {
        let length = squared.sqrt();
        Self {
            length,
            unit: (vector / length).into(),
        }
    }
}

struct Partials<T> {
    xx: Array2<T>,
    cx: Array2<T>,
    cc: Array2<T>,
    jac: Array2<T>,
}

impl<T: Scalar> Partials<T> {
    fn new(n: usize) -> Self {
        Self {
            xx: Array2::zeros((3 * n, 3 * n)),
            cx: Array2::zeros((n, 3 * n)),
            cc: Array2::zeros((n, n)),
            jac: Array2::zeros((n, 3 * n)),
        }
    }

    fn finish(mut self) -> Array2<T> {
        let jh = self.jac.t().mapv(Scalar::conjugate);
        let mixed = jh.dot(&self.cx);
        for ((i, j), v) in self.xx.indexed_iter_mut() {
            *v += mixed[(i, j)] + mixed[(j, i)].conjugate();
        }
        drop(mixed);
        drop(self.cx);
        let cj = self.cc.dot(&self.jac);
        ndarray::linalg::general_mat_mul(T::one(), &jh, &cj, T::one(), &mut self.xx);
        self.xx
    }

    fn panel(self, v: &Array2<T>) -> Array2<T> {
        let jc = self.jac.dot(v);
        let mut y = self.xx.dot(v);
        let k = self.cc.dot(&jc) + self.cx.dot(v);
        ndarray::linalg::general_mat_mul(
            T::one(),
            &self.jac.t().mapv(Scalar::conjugate),
            &k,
            T::one(),
            &mut y,
        );
        ndarray::linalg::general_mat_mul(
            T::one(),
            &self.cx.t().mapv(Scalar::conjugate),
            &jc,
            T::one(),
            &mut y,
        );
        y
    }
}

// The Cartesian part of one term is d²E/dr² projected along the edges,
// plus (dE/dr)/r times the transverse projector of each edge.
fn scatter<T: Scalar, const N: usize, const E: usize>(
    out: &mut Partials<T>,
    mu: &mut [f64],
    sites: [Site<T>; N],
    ends: [(usize, usize); E],
    edges: [Edge; E],
    first: [f64; E],
    second: [[f64; E]; E],
    mixed: [[f64; E]; N],
    cn_first: [f64; N],
    cn_second: [[f64; N]; N],
) {
    let mut local = [[[[0.0; 3]; 3]; N]; N];
    for (e, &(a, b)) in ends.iter().enumerate() {
        let transverse = first[e] / edges[e].length;
        for (f, &(c, d)) in ends.iter().enumerate() {
            let radial = second[e][f] - if e == f { transverse } else { 0.0 };
            for u in 0..3 {
                for v in 0..3 {
                    let h = radial * edges[e].unit[u] * edges[f].unit[v]
                        + if e == f && u == v { transverse } else { 0.0 };
                    local[a][c][u][v] += h;
                    local[a][d][u][v] -= h;
                    local[b][c][u][v] -= h;
                    local[b][d][u][v] += h;
                }
            }
        }
    }
    for (a, i) in sites.iter().enumerate() {
        mu[i.atom] += cn_first[a];
        for (b, j) in sites.iter().enumerate() {
            let phase = i.phase.conjugate() * j.phase;
            out.cc[(i.atom, j.atom)] += phase * cn_second[a][b];
            for u in 0..3 {
                let mut cross = 0.0;
                for (e, &(l, r)) in ends.iter().enumerate() {
                    if b == l {
                        cross -= mixed[a][e] * edges[e].unit[u];
                    }
                    if b == r {
                        cross += mixed[a][e] * edges[e].unit[u];
                    }
                }
                out.cx[(i.atom, 3 * j.atom + u)] += phase * cross;
                for v in 0..3 {
                    out.xx[(3 * i.atom + u, 3 * j.atom + v)] += phase * local[a][b][u][v];
                }
            }
        }
    }
}

fn cn_radial(r: f64, rc: f64) -> (f64, f64) {
    let p = 1.0 / (1.0 + (-16.0 * (rc / r - 1.0)).exp());
    let slope = -16.0 * rc / (r * r);
    let d = p * (1.0 - p) * slope;
    (d, d * ((1.0 - 2.0 * p) * slope - 2.0 / r))
}

fn bj_radial(r: f64, ratio: f64, p: D3Parameters) -> HyperDual {
    let x = HyperDual {
        value: r,
        x: 1.0,
        y: 1.0,
        xy: 0.0,
    };
    let x2 = x * x;
    let x6 = x2 * x2 * x2;
    let r0 = p.a1 * ratio.sqrt() + p.a2;
    -(x6 + HyperDual::constant(r0.powi(6))).recip() * p.s6
        - (x6 * x2 + HyperDual::constant(r0.powi(8))).recip() * (ratio * p.s8)
}

const TRIANGLE: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

fn atm_term<T: Scalar>(
    out: &mut Partials<T>,
    mu: &mut [f64],
    sites: [Site<T>; 3],
    edges: [Edge; 3],
    pairs: [[f64; 6]; 3],
    radius: f64,
    p: D3Parameters,
) {
    let [a, b, c] = sites.map(|s| s.atom);
    let scale = p.s9 * atm::triple_scale(a, b, c);
    let c9 = (pairs[0][0] * pairs[1][0] * pairs[2][0]).sqrt() * scale;
    let mut log_first = [0.0; 3];
    let mut log_second = [[0.0; 3]; 3];
    for (e, (i, j)) in TRIANGLE.into_iter().enumerate() {
        let [v, di, dj, dii, dij, djj] = pairs[e];
        let (a, b) = (di / v, dj / v);
        log_first[i] += 0.5 * a;
        log_first[j] += 0.5 * b;
        log_second[i][i] += 0.5 * (dii / v - a * a);
        log_second[j][j] += 0.5 * (djj / v - b * b);
        let cross = 0.5 * (dij / v - a * b);
        log_second[i][j] += cross;
        log_second[j][i] += cross;
    }
    let mut radial = 0.0;
    let mut first = [0.0; 3];
    let mut second = [[0.0; 3]; 3];
    for x in 0..3 {
        for y in 0..=x {
            let r = std::array::from_fn(|e| HyperDual {
                value: edges[e].length,
                x: f64::from(e == x),
                y: f64::from(e == y),
                xy: 0.0,
            });
            let h = geometry::atm_radial(r, radius, p.alp + 2.0);
            radial = h.value * c9;
            first[x] = h.x * c9;
            second[x][y] = h.xy * c9;
            second[y][x] = second[x][y];
        }
    }
    let mixed = log_first.map(|d| first.map(|r| r * d));
    let cn_first = log_first.map(|d| radial * d);
    let cn_second = std::array::from_fn(|i| {
        std::array::from_fn(|j| radial * (log_second[i][j] + log_first[i] * log_first[j]))
    });
    scatter(
        out, mu, sites, TRIANGLE, edges, first, second, mixed, cn_first, cn_second,
    );
}

/// Prepared coordination numbers and coefficient derivatives at one geometry.
pub struct D3AnalyticalHessian {
    structure: Structure,
    model: D3Dispersion,
    pairs: Vec<[f64; 6]>,
    wraps: Vec<Vector3<f64>>,
    image_bytes: u128,
}

fn admit(n: usize, bytes: usize, extra: u128) -> Result<()> {
    // Includes C6 derivatives, model tables, partials, products and result storage.
    let required = (n as u128)
        .pow(2)
        .saturating_mul(56 + 40 * bytes as u128)
        .saturating_add(extra);
    if required > 2_000_000_000 {
        return Err(Error::InvalidInput(format!(
            "D3 Hessian requires {required} bytes"
        )));
    }
    Ok(())
}

impl D3AnalyticalHessian {
    /// Prepare D3(BJ) at a fixed geometry. All lengths are in bohr.
    pub fn new(structure: &Structure, parameters: D3Parameters, cutoff: D3Cutoff) -> Result<Self> {
        let cutoff = cutoff.validate()?;
        let atm_active = parameters.s9.abs() >= f64::EPSILON;
        let max_cutoff = cutoff.two_body.max(cutoff.coordination).max(if atm_active {
            cutoff.three_body
        } else {
            0.0
        });
        // Both translation representations coexist during phase packing. A row can
        // contain every atom in every ATM image, including spare Vec capacity.
        let images = geometry::image_count(structure, max_cutoff).map_err(Error::InvalidInput)?;
        let atm_images = if atm_active {
            geometry::image_count(structure, cutoff.three_body).map_err(Error::InvalidInput)?
        } else {
            0
        };
        let row_bytes = std::mem::size_of::<(Site<Complex<f64>>, Vector3<f64>, Edge)>() as u128;
        let image_bytes = images.saturating_mul(96).saturating_add(
            atm_images
                .saturating_mul(structure.natoms as u128)
                .saturating_mul(3 * row_bytes),
        );
        admit(structure.natoms, 8, image_bytes)?;
        let model = D3Dispersion::new(parameters, structure)?.with_cutoff(cutoff)?;
        let canonical = model.validated_structure(structure)?.into_owned();
        let translations = super::d3_translations_for_cutoff(&canonical, cutoff.coordination)?;
        let cn = super::ncoord::coordination_numbers_parallel(
            &canonical,
            &translations,
            cutoff.coordination,
            &model.model.covalent_radii,
            &model.execution,
        )?;
        let pairs = model.model.c6_curvature(&cn);
        let mut wraps = vec![Vector3::zeros(); structure.natoms];
        if let Some(l) = &structure.lattice {
            if structure.periodic != mctc::io::PeriodicBoundary::None {
                let inv = l
                    .vectors
                    .try_inverse()
                    .ok_or_else(|| Error::InvalidInput("singular D3 cell".into()))?;
                for (i, shift) in wraps.iter_mut().enumerate() {
                    *shift =
                        (inv * (structure.positions[i] - canonical.positions[i])).map(f64::round);
                }
            }
        }
        Ok(Self {
            structure: canonical,
            model,
            pairs,
            wraps,
            image_bytes,
        })
    }

    fn partials<T: Scalar>(&self, q: [f64; 3]) -> Result<Partials<T>> {
        let s = &self.structure;
        let n = s.natoms;
        admit(n, std::mem::size_of::<T>(), self.image_bytes)?;
        let p = self.model.parameters();
        let cutoff = self.model.cutoff();
        let max = cutoff
            .two_body
            .max(cutoff.coordination)
            .max(if p.s9.abs() >= f64::EPSILON {
                cutoff.three_body
            } else {
                0.0
            });
        let tr =
            geometry::lattice_translations_with_indices(s, max).map_err(Error::InvalidInput)?;
        let q = Vector3::from(q);
        let translations: Vec<_> = tr
            .into_iter()
            .map(|(shift, xyz)| {
                (
                    T::phase(-TAU * q.dot(&Vector3::from(shift.map(f64::from)))),
                    Vector3::from(xyz),
                )
            })
            .collect();
        let phases: Vec<_> = self
            .wraps
            .iter()
            .map(|w| T::phase(TAU * q.dot(w)))
            .collect();
        let mut out = Partials::new(n);
        let mut mu = vec![0.; n];
        let data = &self.model.model;
        for i in 0..n {
            let one = Site {
                atom: i,
                phase: phases[i],
            };
            let mut neighbors = Vec::new();
            for j in 0..=i {
                let base = s.positions[j] - s.positions[i];
                let w = if i == j { 0.5 } else { 1.0 };
                for &(phase, shift) in &translations {
                    let v = base + shift;
                    let sq = v.norm_squared();
                    if sq < f64::EPSILON || sq > max * max {
                        continue;
                    }
                    let edge = Edge::new(v, sq);
                    let two = Site {
                        atom: j,
                        phase: phases[j] * phase,
                    };
                    if sq <= cutoff.coordination.powi(2) && sq >= 1e-12 {
                        let (d, _) =
                            cn_radial(edge.length, data.covalent_radii[i] + data.covalent_radii[j]);
                        for site in [one, two] {
                            let l = site.phase.conjugate() * one.phase;
                            let r = site.phase.conjugate() * two.phase;
                            for a in 0..3 {
                                let g = w * d * edge.unit[a];
                                out.jac[(site.atom, 3 * i + a)] += l * (-g);
                                out.jac[(site.atom, 3 * j + a)] += r * g;
                            }
                        }
                    }
                    if (p.s6.abs() >= f64::EPSILON || p.s8.abs() >= f64::EPSILON)
                        && sq <= cutoff.two_body.powi(2)
                    {
                        let h = bj_radial(edge.length, 3. * data.r4r2[i] * data.r4r2[j], p) * w;
                        let [c, di, dj, dii, dij, djj] = self.pairs[i * n + j];
                        scatter(
                            &mut out,
                            &mut mu,
                            [one, two],
                            [(0, 1)],
                            [edge],
                            [h.x * c],
                            [[h.xy * c]],
                            [[di * h.x], [dj * h.x]],
                            [di * h.value, dj * h.value],
                            [
                                [dii * h.value, dij * h.value],
                                [dij * h.value, djj * h.value],
                            ],
                        );
                    }
                    if p.s9.abs() >= f64::EPSILON && sq <= cutoff.three_body.powi(2) {
                        neighbors.push((two, v, edge));
                    }
                }
            }
            for &(two, v, edge) in &neighbors {
                let j = two.atom;
                for &(three, w, other) in &neighbors {
                    let k = three.atom;
                    if k > j {
                        break;
                    }
                    let diff = w - v;
                    let squared = diff.norm_squared();
                    if squared < f64::EPSILON || squared > cutoff.three_body.powi(2) {
                        continue;
                    }
                    let radius = (4.0_f64 / 3.0).powi(3)
                        * data.vdw_radius(i, j)
                        * data.vdw_radius(i, k)
                        * data.vdw_radius(j, k);
                    atm_term(
                        &mut out,
                        &mut mu,
                        [one, two, three],
                        [edge, other, Edge::new(diff, squared)],
                        [
                            self.pairs[i * n + j],
                            self.pairs[i * n + k],
                            self.pairs[j * n + k],
                        ],
                        radius,
                        p,
                    );
                }
            }
        }
        // The zero-order CN adjoint multiplies the second derivative of each CN edge.
        for i in 0..n {
            for j in 0..=i {
                let base = s.positions[j] - s.positions[i];
                let w = if i == j { mu[i] } else { mu[i] + mu[j] };
                for &(phase, shift) in &translations {
                    let v = base + shift;
                    let sq = v.norm_squared();
                    if sq < 1e-12 || sq > cutoff.coordination.powi(2) {
                        continue;
                    }
                    let e = Edge::new(v, sq);
                    let (d, dd) =
                        cn_radial(e.length, data.covalent_radii[i] + data.covalent_radii[j]);
                    let t = d / e.length;
                    let cross = phases[i].conjugate() * phases[j] * phase;
                    for a in 0..3 {
                        for b in 0..3 {
                            let h = w
                                * ((dd - t) * e.unit[a] * e.unit[b] + if a == b { t } else { 0. });
                            out.xx[(3 * i + a, 3 * i + b)] += T::one() * h;
                            out.xx[(3 * j + a, 3 * j + b)] += T::one() * h;
                            out.xx[(3 * i + a, 3 * j + b)] += cross * (-h);
                            out.xx[(3 * j + a, 3 * i + b)] += cross.conjugate() * (-h);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// Gamma Hessian with axes (atom, atom, Cartesian, Cartesian).
    pub fn hessian(&self) -> Result<Array4<f64>> {
        let n = self.structure.natoms;
        Ok(self
            .partials::<f64>([0.; 3])?
            .finish()
            .into_shape_with_order((n, 3, n, 3))?
            .permuted_axes([0, 2, 1, 3]))
    }

    /// Apply the Gamma Hessian to rows of Cartesian directions.
    pub fn hessian_block(&self, directions: &Array2<f64>) -> Result<Array2<f64>> {
        let n = self.structure.natoms;
        if directions.ncols() != 3 * n || directions.iter().any(|x| !x.is_finite()) {
            return Err(Error::InvalidInput("invalid D3 Hessian panel".into()));
        }
        admit(n, 8, self.image_bytes + 8 * directions.len() as u128 * 5)?;
        Ok(self
            .partials::<f64>([0.; 3])?
            .panel(&directions.t().to_owned())
            .reversed_axes())
    }

    /// Apply the Gamma Hessian to one (atom, Cartesian) direction.
    pub fn hessian_vector(&self, direction: &Array2<f64>) -> Result<Array2<f64>> {
        let n = self.structure.natoms;
        if direction.dim() != (n, 3) {
            return Err(Error::InvalidInput("invalid D3 Hessian direction".into()));
        }
        let flat = Array2::from_shape_vec((1, 3 * n), direction.iter().copied().collect())?;
        Ok(self.hessian_block(&flat)?.into_shape_with_order((n, 3))?)
    }

    /// Bloch force matrix for a fractional reciprocal coordinate.
    pub fn force_matrix_at_q(&self, q: [f64; 3]) -> Result<Array2<Complex<f64>>> {
        let flags = mctc::lattice::periodic_flags(self.structure.periodic);
        if (0..3).any(|a| !q[a].is_finite() || (!flags[a] && q[a] != 0.)) {
            return Err(Error::InvalidInput("invalid D3 Bloch wave vector".into()));
        }
        if q.iter().all(|v| *v == v.round()) {
            let n = self.structure.natoms;
            admit(n, 8, self.image_bytes + 16 * (3 * n as u128).pow(2))?;
            return Ok(self
                .partials::<f64>([0.; 3])?
                .finish()
                .mapv(|v| Complex::new(v, 0.)));
        }
        Ok(self
            .partials::<Complex<f64>>(q.map(|v| v - v.round()))?
            .finish())
    }
}
