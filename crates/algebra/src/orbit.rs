//! Cartesian orbit selection for linear and tensor responses.

pub type Mapping = (usize, usize, f64);
use crate::Real;
use nalgebra::{DMatrix, Matrix3, SymmetricEigen, Vector3};

// An uncovered unit dimension has a Cartesian projection of at least 1/sqrt(N).
// Require a finite pivot to avoid reconstructing missing partners by subtraction.
const MIN_PIVOT: Real = 0.25;

fn signed_rotations() -> Vec<Matrix3<Real>> {
    let mut out = Vec::with_capacity(48);
    for p in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        for mask in 0..8 {
            out.push(Matrix3::from_fn(|i, j| {
                if i != p[j] {
                    0.
                } else if (mask >> j) & 1 == 0 {
                    1.
                } else {
                    -1.
                }
            }));
        }
    }
    out
}

/// Return orthogonal operations with a unique element-preserving atom permutation.
pub fn molecular_operations(
    sites: &[[Real; 3]],
    kinds: &[usize],
    tolerance: Real,
    general: bool,
) -> Vec<(Matrix3<Real>, Vec<usize>)> {
    let mut rotations = signed_rotations();
    if general {
        let points: Vec<_> = sites.iter().copied().map(Vector3::from).collect();
        if let Some(axis) = points
            .iter()
            .max_by(|a, b| a.norm_squared().total_cmp(&b.norm_squared()))
            .and_then(|v| v.try_normalize(tolerance))
        {
            if points.iter().all(|v| axis.cross(v).norm() <= tolerance) {
                // A finite axial subgroup spans the vector and symmetric-tensor responses.
                let i = (0..3)
                    .min_by(|&i, &j| axis[i].abs().total_cmp(&axis[j].abs()))
                    .unwrap();
                let e = Vector3::from_fn(|j, _| Real::from(j == i));
                let y = axis.cross(&e).normalize();
                let frame = Matrix3::from_columns(&[axis, y, axis.cross(&y)]);
                rotations.retain(|r| r[(0, 0)] != 0.);
                for r in &mut rotations {
                    *r = frame * (*r) * frame.transpose();
                }
                rotations[0] = Matrix3::identity();
            } else {
                for r in frame_rotations(sites, kinds, tolerance) {
                    if !rotations.iter().any(|p| (p - r).amax() < 1e-9) {
                        rotations.push(r);
                    }
                }
            }
        }
    }
    rotations
        .into_iter()
        .filter_map(|r| {
            let mut atoms = Vec::with_capacity(sites.len());
            for (i, p) in sites.iter().enumerate() {
                let pos = r * Vector3::from(*p);
                let mut matches = (0..sites.len()).filter(|&j| {
                    kinds[i] == kinds[j]
                        && (pos - Vector3::from(sites[j])).norm_squared() <= tolerance * tolerance
                });
                let j = matches.next()?;
                if matches.next().is_some() || atoms.contains(&j) {
                    return None;
                }
                atoms.push(j);
            }
            Some((r, atoms))
        })
        .collect()
}

fn frame_rotations(sites: &[[Real; 3]], kinds: &[usize], tolerance: Real) -> Vec<Matrix3<Real>> {
    let points: Vec<_> = sites.iter().copied().map(Vector3::from).collect();
    let Some((i, x)) = points
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.norm_squared().total_cmp(&b.norm_squared()))
    else {
        return Vec::new();
    };
    let Some((j, y)) = points.iter().enumerate().max_by(|(_, a), (_, b)| {
        x.cross(a)
            .norm_squared()
            .total_cmp(&x.cross(b).norm_squared())
    }) else {
        return Vec::new();
    };
    if x.cross(y).norm() <= tolerance * x.norm() {
        return Vec::new();
    }
    let frame = |a: &Vector3<Real>, b: &Vector3<Real>| {
        let e1 = a.normalize();
        b.cross(&e1)
            .try_normalize(tolerance)
            .map(|e3| Matrix3::from_columns(&[e1, e3.cross(&e1), e3]))
    };
    let Some(src) = frame(x, y) else {
        return Vec::new();
    };
    let xnorm = x.norm();
    let ynorm = y.norm();
    let dot = x.dot(y);
    let mut rotations = Vec::new();
    for (a, u) in points.iter().enumerate() {
        if kinds[a] != kinds[i] || (u.norm() - xnorm).abs() > tolerance {
            continue;
        }
        for (b, v) in points.iter().enumerate() {
            if kinds[b] != kinds[j]
                || (v.norm() - ynorm).abs() > tolerance
                || (u.dot(v) - dot).abs() > tolerance * (xnorm + ynorm)
            {
                continue;
            }
            if let Some(mut dst) = frame(u, v) {
                rotations.push(dst * src.transpose());
                dst.column_mut(2).neg_mut();
                rotations.push(dst * src.transpose());
            }
        }
    }
    rotations
}

struct Images<const N: usize> {
    basis: Vec<[Real; N]>,
    directions: Vec<[Real; N]>,
    sources: Vec<(usize, usize)>,
}

impl<const N: usize> Images<N> {
    fn new() -> Self {
        Self {
            basis: Vec::new(),
            directions: Vec::new(),
            sources: Vec::new(),
        }
    }

    fn remainder(&self, mut vector: [Real; N]) -> [Real; N] {
        for q in &self.basis {
            let dot: Real = vector.iter().zip(q).map(|(a, b)| a * b).sum();
            for i in 0..N {
                vector[i] -= dot * q[i];
            }
        }
        vector
    }

    fn insert(&mut self, slot: usize, operation: usize, vector: [Real; N]) {
        if self.basis.len() == N {
            return;
        }
        let remainder = self.remainder(vector);
        let norm = remainder.iter().map(|x| x * x).sum::<Real>().sqrt();
        if norm > MIN_PIVOT {
            self.basis.push(remainder.map(|x| x / norm));
            self.directions.push(vector);
            self.sources.push((slot, operation));
        }
    }

    fn inverse_map(self) -> Option<Vec<Vec<Mapping>>> {
        let matrix = DMatrix::from_iterator(N, N, self.directions.into_iter().flatten());
        let inverse = matrix.try_inverse()?;
        // Limit the amplification of numerical errors in the rotated responses.
        if inverse.norm() > 16.0 {
            return None;
        }
        Some(
            inverse
                .column_iter()
                .map(|col| {
                    col.iter()
                        .zip(&self.sources)
                        .filter(|(v, _)| v.abs() > 1e-14)
                        .map(|(&v, &(slot, operation))| (slot, operation, v))
                        .collect()
                })
                .collect(),
        )
    }
}

/// Use rotation images as a basis for each site or electric tensor.
pub fn representatives<const N: usize, Op>(
    ops: &[Op],
    groups: usize,
    order: impl IntoIterator<Item = usize>,
    image: impl Fn(&Op, usize, usize) -> (usize, [Real; N]),
) -> Option<(Vec<usize>, Vec<Vec<Mapping>>)> {
    let mut reps = Vec::new();
    let mut local: Vec<_> = (0..groups).map(|_| Images::new()).collect();
    for index in order {
        let (group, axis) = (index / N, index % N);
        let (_, dir) = image(&ops[0], group, axis);
        let remainder = local[group].remainder(dir);
        // Require a well-conditioned reconstruction before omitting a seed.
        if local[group].basis.len() == N
            || remainder.iter().map(|x| x * x).sum::<Real>() <= MIN_PIVOT * MIN_PIVOT
        {
            continue;
        }
        let slot = reps.len();
        reps.push(index);
        for (g, op) in ops.iter().enumerate() {
            let (to, vector) = image(op, group, axis);
            local[to].insert(slot, g, vector);
        }
    }
    let maps = local
        .into_iter()
        .map(Images::inverse_map)
        .collect::<Option<Vec<_>>>()?;
    Some((reps, maps.into_iter().flatten().collect()))
}

const DIRECTION_TOLERANCE: Real = 1e-6;

pub struct DisplacementSeed {
    pub direction: Vector3<Real>,
    pub reverse: Option<usize>,
}

pub type DisplacementBasis = Vec<(usize, usize)>;

pub fn displacement_directions(
    site: &[usize],
    rotation: impl Fn(usize) -> Matrix3<Real>,
) -> (Vec<DisplacementSeed>, DisplacementBasis) {
    // An orbit minor has degree at most three in the direction components.
    // Four samples per axis detect the maximum rank, including in a reversal subspace.
    let mut candidates = vec![
        Vector3::x(),
        Vector3::y(),
        Vector3::z(),
        Vector3::new(1., 2., 3.),
    ];
    for x in 0..4 {
        for y in 0..4 {
            for z in 0..4 {
                if x + y + z != 0 {
                    candidates.push(Vector3::new(x as Real, y as Real, z as Real));
                }
            }
        }
    }
    let mut reversible = Vec::new();
    for &op in site {
        let sum = rotation(op) + Matrix3::identity();
        let eig = SymmetricEigen::new(sum.transpose() * sum);
        let mut projection = Matrix3::zeros();
        for (axis, &value) in eig.eigenvalues.iter().enumerate() {
            if value < DIRECTION_TOLERANCE.powi(2) {
                let vector = eig.eigenvectors.column(axis);
                projection += vector * vector.transpose();
            }
        }
        reversible.extend(
            candidates.iter().filter_map(|direction| {
                (projection * direction).try_normalize(DIRECTION_TOLERANCE)
            }),
        );
    }

    let mut span = Vec::new();
    let mut basis = Vec::new();
    let mut displacements = Vec::new();
    while span.len() < 3 {
        let mut best = None;
        let mut best_score = (span.len(), false);
        let mut best_volume = 0.0;
        for direction in reversible
            .iter()
            .copied()
            .chain(candidates.iter().map(|d| d.normalize()))
        {
            let mut trial = span.clone();
            let mut added = Vec::new();
            let mut volume = 1.0;
            // Pivot on the largest residual to limit error in the basis inverse.
            while trial.len() < 3 {
                let (op, residual, norm) = site
                    .iter()
                    .map(|&op| {
                        let rotated = rotation(op) * direction;
                        let residual = trial.iter().fold(rotated, |v, q| v - q * v.dot(q));
                        (op, residual, residual.norm())
                    })
                    .max_by(|a, b| a.2.total_cmp(&b.2))
                    .expect("each site has an identity operation");
                if norm <= DIRECTION_TOLERANCE {
                    break;
                }
                trial.push(residual / norm);
                added.push(op);
                volume *= norm;
            }
            let reverse = site
                .iter()
                .copied()
                .find(|&op| (rotation(op) * direction + direction).norm() < DIRECTION_TOLERANCE);
            let score = (trial.len(), reverse.is_some());
            if score > best_score || (score == best_score && volume > best_volume + 1e-12) {
                best_score = score;
                best_volume = volume;
                best = Some((direction, reverse, trial, added));
            }
            if score == (3, true) && volume >= 1.0 - 1e-12 {
                break;
            }
        }
        let (direction, reverse, trial, added) = best.expect("Cartesian axes span the cell");
        basis.extend(added.into_iter().map(|op| (displacements.len(), op)));
        displacements.push(DisplacementSeed { direction, reverse });
        span = trial;
    }
    (displacements, basis)
}

pub struct DisplacementOrbit {
    pub atom: usize,
    pub equivalent: Vec<(usize, usize)>,
    pub displacements: Vec<DisplacementSeed>,
    pub basis: Vec<(usize, usize)>,
}

pub fn displacement_orbits(
    natoms: usize,
    order: usize,
    image: impl Fn(usize, usize) -> usize,
    rotation: impl Fn(usize) -> Matrix3<Real>,
) -> Vec<DisplacementOrbit> {
    let mut seen = vec![false; natoms];
    let mut orbits = Vec::new();
    for atom in 0..natoms {
        if seen[atom] {
            continue;
        }
        let mut equivalent = Vec::new();
        let mut site = Vec::new();
        for op in 0..order {
            let other = image(op, atom);
            if !seen[other] {
                seen[other] = true;
                equivalent.push((other, op));
            }
            if other == atom {
                site.push(op);
            }
        }
        let (displacements, basis) = displacement_directions(&site, &rotation);
        orbits.push(DisplacementOrbit {
            atom,
            equivalent,
            displacements,
            basis,
        });
    }
    orbits
}

/// Reconstruct a full Cartesian operator from its columns along orbit seeds.
pub fn expand_cartesian_columns(
    rect: ndarray::ArrayView2<f64>,
    map: &[Vec<Mapping>],
    atom: impl Fn(usize, usize) -> usize,
    rotation: impl Fn(usize) -> Matrix3<f64>,
) -> ndarray::Array2<f64> {
    let n = map.len();
    assert_eq!(rect.nrows(), n);
    let mut full = ndarray::Array2::zeros((n, n));
    for (j, terms) in map.iter().enumerate() {
        for &(slot, g, factor) in terms {
            let r = rotation(g);
            for source in 0..n / 3 {
                let target = atom(g, source);
                let vector = Vector3::from_fn(|a, _| rect[[source * 3 + a, slot]]);
                for (a, value) in (r * vector).iter().enumerate() {
                    full[[target * 3 + a, j]] += factor * value;
                }
            }
        }
    }
    full
}

/// The operation maps the representative site to this site.
pub struct SiteImage<'a> {
    pub representative: usize,
    pub permutation: &'a [usize],
    pub rotation: Matrix3<Real>,
}

/// Complete the columns of an invariant operator from its representative sites.
/// Each site has three Cartesian coordinates and optionally one scalar descriptor.
/// The scalar coordinates follow all Cartesian coordinates.
pub fn complete_site_columns(matrix: &mut ndarray::Array2<Real>, sites: &[SiteImage<'_>]) {
    let dof = 3 * sites.len();
    let scalar = matrix.ncols() == dof + sites.len();
    for (site, image) in sites.iter().enumerate() {
        let rep = image.representative;
        if site == rep {
            continue;
        }
        let r = image.rotation;
        for (i, &j) in image.permutation.iter().enumerate() {
            let block = Matrix3::from_fn(|a, b| matrix[[3 * i + a, 3 * rep + b]]);
            let block = r * block * r.transpose();
            for a in 0..3 {
                for b in 0..3 {
                    matrix[[3 * j + a, 3 * site + b]] = block[(a, b)];
                }
            }
            if scalar {
                let v = r * Vector3::from_fn(|a, _| matrix[[3 * i + a, dof + rep]]);
                let w = r * Vector3::from_fn(|a, _| matrix[[dof + i, 3 * rep + a]]);
                for a in 0..3 {
                    matrix[[3 * j + a, dof + site]] = v[a];
                    matrix[[dof + j, 3 * site + a]] = w[a];
                }
                matrix[[dof + j, dof + site]] = matrix[[dof + i, dof + rep]];
            }
        }
    }
}
