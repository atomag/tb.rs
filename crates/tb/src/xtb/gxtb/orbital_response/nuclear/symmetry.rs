//! Symmetries of the accepted electronic state and its electric perturbations.

use super::{berry::Links, field_pair::FIELD_PAIRS, *};
use algebra::orbit::{displacement_orbits, representatives, Mapping};
use mctc::io::Structure;
use nalgebra::{Matrix3, Vector3};
use std::collections::{BTreeMap, VecDeque};

const GEOMETRY_TOL: f64 = spg::RESPONSE_SYMPREC_ANGSTROM / 0.529_177_210_92;

#[derive(Clone)]
pub(super) struct Operation {
    pub rotation: Matrix3<f64>,
    pub translation: Vector3<f64>,
    pub atoms: Vec<usize>,
}

pub(super) type AoRows = Vec<Vec<(usize, f64)>>;

fn same_radial_basis(basis: &BasisSet, a: usize, b: usize) -> Result<bool> {
    if basis.nsh_at[a] != basis.nsh_at[b] {
        return Ok(false);
    }
    for local in 0..basis.nsh_at[a] {
        let s = basis.shell_cgto(basis.ish_at[a] + local)?;
        let t = basis.shell_cgto(basis.ish_at[b] + local)?;
        if s.angular != t.angular
            || s.exponents != t.exponents
            || s.coefficients.len() != t.coefficients.len()
            || s.coefficients
                .iter()
                .zip(&t.coefficients)
                .any(|(&x, &y)| (x - y).abs() > 1e-12 * (1. + x.abs().min(y.abs())))
        {
            return Ok(false);
        }
    }
    Ok(true)
}

impl Operation {
    pub fn ao_rows(&self, basis: &BasisSet) -> Result<Option<AoRows>> {
        let rotations = (0..=basis.maxl)
            .map(|l| {
                integral::tblite_shell_rotation(
                    l,
                    std::array::from_fn(|i| std::array::from_fn(|j| self.rotation[(i, j)])),
                )
            })
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(Error::InvalidInput)?;
        let mut rows = vec![Vec::new(); basis.nao];
        for (a, &dest) in self.atoms.iter().enumerate() {
            if !same_radial_basis(basis, a, dest)? {
                return Ok(None);
            }
            for local in 0..basis.nsh_at[a] {
                let src = basis.ish_at[a] + local;
                let dst = basis.ish_at[dest] + local;
                let s = basis.shell_cgto(src)?;
                let block = &rotations[s.angular];
                for (j, row) in block.rows().into_iter().enumerate() {
                    rows[basis.iao_sh[dst] + j] = row
                        .iter()
                        .enumerate()
                        .filter(|(_, v)| v.abs() > 1e-14)
                        .map(|(i, &v)| (basis.iao_sh[src] + i, v))
                        .collect();
                }
            }
        }
        Ok(Some(rows))
    }

    pub fn preserves_charge_kernel(&self, kernel: &Matrix, tol: f64) -> bool {
        kernel.indexed_iter().all(|((i, j), &v)| {
            let target = kernel[[self.atoms[i], self.atoms[j]]];
            (target - v).abs() <= tol * (1. + v.abs().max(target.abs()))
        })
    }

    pub fn preserves_interaction(&self, term: &InteractionCurvature, tol: f64) -> bool {
        let close = |a: f64, b: f64| (a - b).abs() <= tol * (1. + a.abs().max(b.abs()));
        if !self.preserves_charge_kernel(&term.kernel, tol) {
            return false;
        }
        for (i, &u) in self.atoms.iter().enumerate() {
            for (j, &v) in self.atoms.iter().enumerate() {
                let mixed = self.rotation * Vector3::from_fn(|a, _| term.mixed[[3 * i + a, j]]);
                if (0..3).any(|a| !close(mixed[a], term.mixed[[3 * u + a, v]])) {
                    return false;
                }
                if let Some(term) = &term.fixed {
                    let h = self.rotation
                        * Matrix3::from_fn(|a, b| term.hessian[[3 * i + a, 3 * j + b]])
                        * self.rotation.transpose();
                    if (0..3).any(|a| {
                        (0..3).any(|b| !close(h[(a, b)], term.hessian[[3 * u + a, 3 * v + b]]))
                    }) {
                        return false;
                    }
                }
            }
        }
        true
    }

    pub fn rotate_gradient(&self, gradient: ArrayView1<'_, f64>) -> Array1<f64> {
        let mut result = Array1::zeros(gradient.len());
        for (i, &j) in self.atoms.iter().enumerate() {
            let block = self.rotation
                * Vector3::new(gradient[3 * i], gradient[3 * i + 1], gradient[3 * i + 2]);
            for a in 0..3 {
                result[3 * j + a] = block[a];
            }
        }
        result
    }
}

pub(super) fn rotated_element<T>(rows: &AoRows, m: &Array2<T>, i: usize, j: usize) -> T
where
    T: Copy + Default + std::ops::Mul<f64, Output = T> + std::ops::AddAssign,
{
    let mut sum = T::default();
    for &(a, x) in &rows[i] {
        for &(b, y) in &rows[j] {
            sum += m[[a, b]] * (x * y);
        }
    }
    sum
}

fn candidates(s: &Structure) -> Result<Vec<Operation>> {
    let mut ops = Vec::new();
    if s.periodic == PeriodicBoundary::Bulk {
        let l = &s.lattice.as_ref().unwrap().vectors;
        let inv = l
            .try_inverse()
            .ok_or_else(|| Error::InvalidInput("singular response lattice".into()))?;
        let cell = spg::CellInput {
            lattice: std::array::from_fn(|i| std::array::from_fn(|j| l[(i, j)])),
            positions: s
                .positions
                .iter()
                .map(|p| (inv * p.coords).map(|v| v.rem_euclid(1.)).into())
                .collect(),
            types: s
                .elements
                .iter()
                .map(|e| e.atomic_number() as i32)
                .collect(),
        };
        let data = spg::Dataset::new(&cell, GEOMETRY_TOL)
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        for (r, &t) in data.rotations().iter().zip(data.translations()) {
            if let Some(atoms) = spg::atom_permutation(&cell, r, &t, GEOMETRY_TOL) {
                ops.push(Operation {
                    rotation: l * Matrix3::from_fn(|i, j| r[i][j] as f64) * inv,
                    translation: l * Vector3::from(t),
                    atoms,
                });
            }
        }
    } else {
        let center = s.positions.iter().map(|p| p.coords).sum::<Vector3<f64>>() / s.natoms as f64;
        let points: Vec<_> = s.positions.iter().map(|p| p.coords - center).collect();
        let frame: Vec<_> = points.iter().map(|p| (*p).into()).collect();
        let kinds: Vec<_> = s
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .collect();
        for (rotation, atoms) in
            algebra::orbit::molecular_operations(&frame, &kinds, GEOMETRY_TOL, true)
        {
            ops.push(Operation {
                rotation,
                translation: center - rotation * center,
                atoms,
            });
        }
    }
    let id = ops
        .iter()
        .position(|o| {
            (o.rotation - Matrix3::identity()).amax() < 1e-12
                && o.atoms.iter().enumerate().all(|(a, &b)| a == b)
        })
        .ok_or_else(|| Error::Numerical("response group lacks identity".into()))?;
    ops.swap(0, id);
    Ok(ops)
}

pub(super) struct ResponseGroup {
    pub ops: Vec<Operation>,
    projector: Vec<Vec<AoRows>>,
    pub seeds: Vec<(usize, Vector3<f64>)>,
    pub coordinates: Vec<Vec<Mapping>>,
    sites: Vec<(usize, usize)>,
    pub fields: (Vec<usize>, Vec<Vec<Mapping>>),
    pub pairs: (Vec<usize>, Vec<Vec<Mapping>>),
}

impl ResponseGroup {
    pub fn project_matrix(&self, matrix: &Matrix) -> Matrix {
        let mut source = matrix.clone();
        for factor in &self.projector {
            let mut average = source.clone();
            for action in factor {
                for ((i, j), v) in average.indexed_iter_mut() {
                    *v += rotated_element(action, &source, i, j);
                }
            }
            average /= (1 + factor.len()) as f64;
            source = average;
        }
        source
    }

    pub fn with_reference<T>(
        self,
        calc: &mut GxtbCalculation,
        run: impl FnOnce(&mut GxtbCalculation, Self) -> Result<T>,
    ) -> Result<T> {
        let state = calc
            .state()?
            .ok_or_else(|| Error::InvalidInput("missing accepted g-xTB reference".into()))?;
        let density: Vec<_> = state
            .density
            .iter()
            .map(|p| self.project_matrix(p))
            .collect();
        let mut defect = 0.0_f64;
        for (p, avg) in state.density.iter().zip(&density) {
            let max = p.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (&x, &y) in p.iter().zip(avg) {
                defect = defect.max((x - y).abs() / max);
            }
        }
        crate::diagnostics::emit(format_args!(
            "g-xTB reference spin-density asymmetry {defect:.6e}"
        ));
        // A relative AO element change of 0.1% exceeds the default SCF
        // density tolerance by a factor of fifty. Check each spin separately.
        if defect > 1e-3 {
            return Err(Error::InvalidInput(format!("g-xTB reference spin-density asymmetry {defect:.6e} exceeds 1e-3; possible symmetry-broken state")));
        }
        calc.with_response_density(density, |calc| run(calc, self))
    }

    pub fn site_images(&self) -> Vec<algebra::orbit::SiteImage<'_>> {
        self.sites
            .iter()
            .map(|&(representative, g)| algebra::orbit::SiteImage {
                representative,
                permutation: &self.ops[g].atoms,
                rotation: self.ops[g].rotation,
            })
            .collect()
    }

    pub fn project_seeds(&self, values: &Matrix) -> Matrix {
        Matrix::from_shape_fn((self.seeds.len(), values.ncols()), |(k, b)| {
            let (atom, r) = self.seeds[k];
            (0..3).map(|a| r[a] * values[[3 * atom + a, b]]).sum()
        })
    }

    pub fn expand_rows(&self, values: ArrayView2<'_, f64>, width: usize) -> Matrix {
        let mut result = Matrix::zeros((self.coordinates.len(), width));
        for (x, terms) in self.coordinates.iter().enumerate() {
            for &(seed, g, w) in terms {
                let r = self.ops[g].rotation;
                if width == 3 {
                    let v = r * Vector3::from_fn(|i, _| values[[seed, i]]);
                    for a in 0..3 {
                        result[[x, a]] += w * v[a];
                    }
                } else {
                    let mut t = Matrix3::zeros();
                    for (k, (a, b)) in FIELD_PAIRS.into_iter().enumerate() {
                        t[(a, b)] = values[[seed, k]];
                        t[(b, a)] = t[(a, b)];
                    }
                    let t = r * t * r.transpose();
                    for (k, (a, b)) in FIELD_PAIRS.into_iter().enumerate() {
                        result[[x, k]] += w * t[(a, b)];
                    }
                }
            }
        }
        result
    }

    pub fn expand_cartesian(&self, values: ArrayView2<'_, f64>) -> Matrix {
        algebra::orbit::expand_cartesian_columns(
            values,
            &self.coordinates,
            |g, i| self.ops[g].atoms[i],
            |g| self.ops[g].rotation,
        )
    }
    pub fn log(&self, nuclear: usize, fields: usize, pairs: usize) {
        crate::diagnostics::emit(format_args!("g-xTB response symmetry: group order {}, nuclear seeds {}, field seeds {}, pair adjoints {}",self.ops.len(),nuclear,fields,pairs));
    }

    pub fn discover(
        calc: &GxtbCalculation,
        accept: impl Fn(&Operation, f64) -> bool,
    ) -> Result<Self> {
        Self::certify(calc, candidates(calc.prepared_nuclear_structure())?, accept)
    }

    fn certify(
        calc: &GxtbCalculation,
        candidates: Vec<Operation>,
        accept: impl Fn(&Operation, f64) -> bool,
    ) -> Result<Self> {
        let overlap = calc.overlap()?;
        let tol = 128. * f64::EPSILON * (overlap.nrows() as f64).max(16.);
        let scale = 1. + overlap.iter().copied().map(f64::abs).fold(0., f64::max);
        let covariance_error = |g: &Operation| -> Result<Option<f64>> {
            let Some(rows) = g.ao_rows(calc.basis())? else {
                return Ok(None);
            };
            let mut maximum = 0.0_f64;
            for ((i, j), &v) in overlap.indexed_iter() {
                let error = (rotated_element(&rows, overlap, i, j) - v).abs();
                if error > tol * scale {
                    return Ok(None);
                }
                maximum = maximum.max(error);
            }
            Ok(Some(maximum / (tol * scale)))
        };
        let mut radial = BTreeMap::new();
        let mut admissible = |g: &Operation| -> Result<bool> {
            if (g.rotation.transpose() * g.rotation - Matrix3::identity()).amax()
                > 128. * f64::EPSILON
                || !accept(g, tol)
            {
                return Ok(false);
            }
            for (a, &b) in g.atoms.iter().enumerate() {
                if a == b {
                    continue;
                }
                let pair = (a.min(b), a.max(b));
                let equal = match radial.entry(pair) {
                    std::collections::btree_map::Entry::Occupied(e) => *e.get(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        *e.insert(same_radial_basis(calc.basis(), a, b)?)
                    }
                };
                if !equal {
                    return Ok(false);
                }
            }
            Ok(true)
        };
        let mut by_image = BTreeMap::<usize, Vec<usize>>::new();
        for (i, g) in candidates.iter().enumerate() {
            by_image.entry(g.atoms[0]).or_default().push(i);
        }
        let product = |j: usize, i: usize| {
            let (p, q) = (&candidates[j], &candidates[i]);
            let r = p.rotation * q.rotation;
            let atom = p.atoms[q.atoms[0]];
            by_image.get(&atom).and_then(|set| {
                set.iter().copied().find(|&k| {
                    let op = &candidates[k];
                    (op.rotation - r).amax() < 1e-9
                        && op
                            .atoms
                            .iter()
                            .zip(&q.atoms)
                            .all(|(&dest, &src)| dest == p.atoms[src])
                })
            })
        };
        let mut accepted = vec![false; candidates.len()];
        accepted[0] = true;
        let mut bounds = vec![0.; candidates.len()];
        let mut generators = Vec::new();
        let mut projector = Vec::new();
        // A rotation acts within orthonormal harmonic shells. A rotated matrix
        // defect can grow in max norm by at most the largest shell dimension.
        let amplification = (2 * calc.basis().maxl + 1) as f64;
        for (idx, g) in candidates.iter().enumerate().skip(1) {
            if accepted[idx] || !admissible(g)? {
                continue;
            }
            let Some(error) = covariance_error(g)? else {
                continue;
            };
            let mut trial_bounds = bounds.clone();
            trial_bounds[idx] = error;
            let mut next = accepted.clone();
            let mut queue: VecDeque<_> = (0..next.len()).filter(|&i| next[i]).collect();
            let mut closed = true;
            while let Some(i) = queue.pop_front() {
                for &j in generators.iter().chain(std::iter::once(&idx)) {
                    let Some(k) = product(j, i) else {
                        closed = false;
                        break;
                    };
                    if !next[k] {
                        // A word in the generators has one rotated defect per factor.
                        // Check the product directly if the word cannot certify it.
                        let bound = trial_bounds[i] + trial_bounds[j];
                        if !admissible(&candidates[k])? {
                            closed = false;
                            break;
                        }
                        if k != idx && amplification * bound > 1. {
                            let Some(error) = covariance_error(&candidates[k])? else {
                                closed = false;
                                break;
                            };
                            trial_bounds[k] = error;
                        } else {
                            trial_bounds[k] = bound;
                        }
                        next[k] = true;
                        queue.push_back(k);
                    }
                }
                if !closed {
                    break;
                }
            }
            if closed {
                // Average over left cosets of the previous subgroup. Successive
                // averages give the Reynolds projector without visiting every
                // space operation for each matrix element.
                let mut covered = accepted.clone();
                let mut factor = Vec::new();
                for r in 1..next.len() {
                    if !next[r] || covered[r] {
                        continue;
                    }
                    factor.push(
                        candidates[r]
                            .ao_rows(calc.basis())?
                            .expect("certified shell map"),
                    );
                    for h in (0..accepted.len()).filter(|&h| accepted[h]) {
                        covered[product(r, h).expect("closed subgroup")] = true;
                    }
                }
                projector.push(factor);
                accepted = next;
                bounds = trial_bounds;
                generators.push(idx);
            }
        }
        let mut ops: Vec<_> = candidates
            .into_iter()
            .zip(accepted)
            .filter_map(|(g, ok)| ok.then_some(g))
            .collect();
        // Prefer rotations about the origin for electric perturbations.
        ops[1..].sort_by(|a, b| {
            a.translation
                .norm_squared()
                .total_cmp(&b.translation.norm_squared())
        });
        Self::from_operations(ops, projector)
    }

    /// Only perturbations in the reciprocal stencil can reconstruct other link fields.
    /// The geometric group already projected the electronic state and Fock.
    pub fn for_perturbations(
        self,
        calc: &GxtbCalculation,
        links: Option<&Links>,
        thermal: bool,
        interaction: Option<&InteractionCurvature>,
        tol: f64,
    ) -> Result<Self> {
        let preserves = |g: &Operation| {
            links.is_none_or(|l| {
                (0..6).all(|k| {
                    l.image(g, k).is_some_and(|(_, _, phase)| {
                        // A Fermi diagonal response samples the occupied gauge of M-S.
                        !thermal || (phase - nalgebra::Complex::new(1., 0.)).norm() <= 1e-12
                    })
                })
            }) && interaction.is_none_or(|v| g.preserves_interaction(v, tol))
        };
        if self.ops.iter().all(preserves) {
            return Ok(self);
        }
        Self::certify(calc, self.ops, |g, _| preserves(g))
    }

    fn from_operations(ops: Vec<Operation>, projector: Vec<Vec<AoRows>>) -> Result<Self> {
        let natoms = ops[0].atoms.len();
        let sites = displacement_orbits(
            natoms,
            ops.len(),
            |g, i| ops[g].atoms[i],
            |g| ops[g].rotation,
        );
        let mut site_images = vec![(0, 0); natoms];
        let mut seeds = Vec::new();
        let mut coordinates = vec![Vec::new(); 3 * natoms];
        for site in sites {
            let start = seeds.len();
            seeds.extend(site.displacements.iter().map(|d| (site.atom, d.direction)));
            for (atom, g) in site.equivalent {
                site_images[atom] = (site.atom, g);
                let mut images = Matrix3::zeros();
                let mut operations = [0; 3];
                for (k, &(seed, h)) in site.basis.iter().enumerate() {
                    let r = ops[g].rotation * ops[h].rotation;
                    let product = ops
                        .iter()
                        .position(|p| p.atoms[site.atom] == atom && (r - p.rotation).amax() < 1e-9)
                        .ok_or_else(|| {
                            Error::Numerical("missing displacement orbit image".into())
                        })?;
                    operations[k] = product;
                    images.set_column(k, &(r * site.displacements[seed].direction));
                }
                let inv = images
                    .try_inverse()
                    .ok_or_else(|| Error::Numerical("singular displacement orbit".into()))?;
                for a in 0..3 {
                    for (k, &(seed, _)) in site.basis.iter().enumerate() {
                        if inv[(k, a)].abs() > 1e-14 {
                            coordinates[3 * atom + a].push((
                                start + seed,
                                operations[k],
                                inv[(k, a)],
                            ));
                        }
                    }
                }
            }
        }
        let fields = representatives::<3, _>(&ops, 1, 0..3, |g, _, a| {
            (0, g.rotation.column(a).into_owned().into())
        })
        .ok_or_else(|| Error::Numerical("singular electric vector orbit".into()))?;
        let pairs = representatives::<6, _>(&ops, 1, [0, 1, 2, 3, 4, 5], |g, _, lane| {
            let (a, b) = FIELD_PAIRS[lane];
            (
                0,
                FIELD_PAIRS.map(|(i, j)| {
                    if i == j {
                        g.rotation[(i, a)] * g.rotation[(j, b)]
                    } else {
                        g.rotation[(i, a)] * g.rotation[(j, b)]
                            + g.rotation[(j, a)] * g.rotation[(i, b)]
                    }
                }),
            )
        })
        .ok_or_else(|| Error::Numerical("singular electric tensor orbit".into()))?;
        Ok(Self {
            ops,
            seeds,
            coordinates,
            sites: site_images,
            projector,
            fields,
            pairs,
        })
    }
}
