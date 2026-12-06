//! Third nuclear derivatives at fixed Cartesian axes, in atomic units.
use super::*;
use crate::integrals::to_func_1e;

mod fit;
mod ri;
mod spatial;
pub use fit::CubicFit;
pub(super) use ri::ri_cubic;

pub type Coordinate = (usize, usize);

/// Batched contractions for a restricted stationary cubic calculation.
#[doc(hidden)]
pub trait CubicBatch<E> {
    /// Multiply two row-major panels over their common last dimension.
    fn products(&self, left: &[f64], right: &[f64], shape: [usize; 3]) -> Result<Vec<f64>, E>;
    /// Each metric plane stores interatomic lower-triangle pairs. Derivatives act on the smaller atom index.
    fn ri_panel(
        &self,
        owners: &[usize],
        metric: &[f64],
        source: &[f64],
        nc: usize,
        triplets: &[[usize; 3]],
    ) -> Result<Vec<f64>, E>;
    /// Evaluate XC directions from resident orbital coefficients at the supplied grid points.
    fn xc_panel(
        &self,
        points: &[[f64; 3]],
        hosts: &[Option<usize>],
        weights: &[f64],
        triplets: &[[usize; 3]],
    ) -> Result<Vec<f64>, E>;
}

fn invalid(what: &'static str) -> IntegralError {
    IntegralError::CoulombS8IdentityMismatch { what }
}

fn check_coords(coords: &[Coordinate], n: usize) -> Result<(), IntegralError> {
    if coords.iter().any(|&(atom, axis)| atom >= n || axis >= 3) {
        return Err(invalid("invalid atom or axis for cubic nuclear derivative"));
    }
    Ok(())
}

/// Third derivative of the classical pair energy in Ha/bohr³.
/// Each entry contains a position in bohr and a nuclear charge in e.
pub fn repulsion(charges: &[(Vec3, f64)], coords: [Coordinate; 3]) -> Result<f64, IntegralError> {
    check_coords(&coords, charges.len())?;
    let [a, b, c] = coords.map(|(_, axis)| axis);
    let mut out = 0.;
    for (i, &(ri, zi)) in charges.iter().enumerate() {
        if !zi.is_finite() || !ri.iter().all(|x| x.is_finite()) {
            return Err(invalid("nonfinite cubic nuclear charge or position"));
        }
        for (j, &(rj, zj)) in charges[..i].iter().enumerate() {
            let r: Vec3 = std::array::from_fn(|x| ri[x] - rj[x]);
            let r2 = r.iter().map(|x| x * x).sum::<f64>();
            if r2 == 0. {
                return Err(invalid("coincident nuclei in cubic repulsion"));
            }
            let sign: f64 = coords
                .iter()
                .map(|&(p, _)| f64::from(p == i) - f64::from(p == j))
                .product();
            let delta =
                f64::from(a == b) * r[c] + f64::from(b == c) * r[a] + f64::from(c == a) * r[b];
            out += sign * zi * zj * (3. * delta - 15. * r[a] * r[b] * r[c] / r2)
                / (r2 * r2 * r2.sqrt());
        }
    }
    Ok(out)
}

/// Operators use the physical shell owners. Attraction also moves its charge centers.
pub enum PairOperator<'a> {
    Overlap,
    Kinetic,
    Attraction(&'a [(Vec3, f64)]),
}

/// Nuclear derivative expansion in the relative coordinates of a three-center shell block.
pub struct RelativeRi {
    pub keys: Vec<Vec<Coordinate>>,
    pub rows: Vec<BTreeMap<usize, f64>>,
}

impl RelativeRi {
    pub fn new(owners: [usize; 3], requests: &[Vec<Coordinate>]) -> Result<Self, IntegralError> {
        let mut sites = owners.to_vec();
        sites.sort_unstable();
        sites.dedup();
        let origin = owners[2];
        let mut rows = BTreeMap::<Vec<Coordinate>, usize>::new();
        let mut keys = Vec::new();
        let mut plans = Vec::with_capacity(requests.len());
        for request in requests {
            if request.len() > 3 || request.is_empty() || request.iter().any(|c| c.1 >= 3) {
                return Err(invalid("invalid relative RI derivative"));
            }
            let mut terms = vec![(Vec::new(), 1.)];
            for &(atom, axis) in request {
                if atom == origin {
                    terms = terms
                        .into_iter()
                        .flat_map(|(key, w)| {
                            sites.iter().filter(move |&&s| s != origin).map(move |&s| {
                                let mut k = key.clone();
                                k.push((s, axis));
                                (k, -w)
                            })
                        })
                        .collect();
                } else {
                    for (key, _) in &mut terms {
                        key.push((atom, axis));
                    }
                }
            }
            let mut coefficients = BTreeMap::new();
            for (mut key, weight) in terms {
                key.sort_unstable();
                let id = *rows.entry(key.clone()).or_insert_with(|| {
                    keys.push(key);
                    keys.len() - 1
                });
                *coefficients.entry(id).or_insert(0.) += weight;
            }
            plans.push(coefficients);
        }
        Ok(Self { keys, rows: plans })
    }
}

impl Basis {
    /// Row-major function block for three atom-axis derivatives of one shell pair.
    pub fn cubic_pair(
        &self,
        indices: [usize; 2],
        coords: [Coordinate; 3],
        op: PairOperator<'_>,
    ) -> Result<Vec<f64>, IntegralError> {
        self.pair_jet(indices, &coords, op)
    }

    /// A shell-pair derivative of order zero through three in the input coordinate order.
    pub fn pair_jet(
        &self,
        indices: [usize; 2],
        coords: &[Coordinate],
        op: PairOperator<'_>,
    ) -> Result<Vec<f64>, IntegralError> {
        Ok(self
            .pair_shell_jets(indices, &[coords.to_vec()], op)?
            .remove(0))
    }

    /// Share raised primitive blocks across all requested derivatives of one shell pair.
    pub fn pair_shell_jets(
        &self,
        indices: [usize; 2],
        coords: &[Vec<Coordinate>],
        op: PairOperator<'_>,
    ) -> Result<Vec<Vec<f64>>, IntegralError> {
        for key in coords {
            check_coords(key, self.atoms().len())?;
            if key.len() > 3 {
                return Err(invalid("pair jet requires at most three coordinates"));
            }
        }
        if indices.iter().any(|&i| i >= self.shells().len()) {
            return Err(invalid("invalid shell index for cubic pair"));
        }
        let shells = indices.map(|i| &self.shells()[i]);
        let owners = indices.map(|i| self.shell_atom()[i]);
        let mut cart = vec![vec![0.; shells[0].n_cart() * shells[1].n_cart()]; coords.len()];
        match op {
            PairOperator::Attraction(charges) => {
                for &(center, z) in charges {
                    let owner = self
                        .atom_at(center)
                        .ok_or(IntegralError::ChargeNotOnAtom { center })?;
                    if !z.is_finite() {
                        return Err(invalid("nonfinite cubic attraction charge"));
                    }
                    pair_terms(
                        shells,
                        owners,
                        owner,
                        coords,
                        |a, b, s, out| os::nuclear_into(a, b, &[(center, z)], s, out),
                        &mut cart,
                    )?;
                }
            }
            _ => {
                let fixed = usize::from(shells[1].l() >= shells[0].l());
                let eval = match op {
                    PairOperator::Kinetic => os::kinetic_into,
                    _ => os::overlap_into,
                };
                pair_terms(shells, owners, owners[fixed], coords, eval, &mut cart)?;
            }
        }
        Ok(cart
            .into_iter()
            .map(|v| to_func_1e(v, shells[0], shells[1]))
            .collect())
    }
}

fn pair_terms<F>(
    shells: [&Shell; 2],
    owners: [usize; 2],
    origin: usize,
    coords: &[Vec<Coordinate>],
    eval: F,
    out: &mut [Vec<f64>],
) -> Result<(), IntegralError>
where
    F: Fn(Prim, Prim, f64, &mut [f64]),
{
    // Translation expresses every nuclear derivative as derivatives of the two Gaussian centers.
    let mut terms = std::collections::BTreeMap::<Vec<(usize, usize)>, Vec<(usize, f64)>>::new();
    for (row, key) in coords.iter().enumerate() {
        for mask in 0..1usize << key.len() {
            let mut steps = Vec::with_capacity(key.len());
            let mut weight = 1.;
            for (i, &(atom, axis)) in key.iter().enumerate() {
                let side = (mask >> i) & 1;
                weight *= f64::from(owners[side] == atom) - f64::from(origin == atom);
                steps.push((side, axis));
            }
            if weight == 0. {
                continue;
            }
            for (side, shell) in shells.iter().enumerate() {
                let raised = shell.l() + steps.iter().filter(|&&(s, _)| s == side).count();
                if raised > MAX_L {
                    return Err(IntegralError::AngularMomentumTooHigh {
                        l: raised,
                        max: MAX_L,
                    });
                }
            }
            steps.sort_unstable();
            let targets = terms.entry(steps).or_default();
            if let Some((_, w)) = targets.last_mut().filter(|(r, _)| *r == row) {
                *w += weight;
            } else {
                targets.push((row, weight));
            }
        }
    }
    if terms.is_empty() {
        return Ok(());
    }
    let size = shells[0].n_cart() * shells[1].n_cart();
    let mut contracted = vec![vec![0.; size]; terms.len()];
    for a in 0..shells[0].n_prim() {
        for b in 0..shells[1].n_prim() {
            let exps = [shells[0].exponents()[a], shells[1].exponents()[b]];
            let coeff = shells[0].primitive_coeff(a) * shells[1].primitive_coeff(b);
            let mut cache = PairPrimitiveCache::new();
            for (steps, dest) in terms.keys().zip(&mut contracted) {
                let block = pair_primitive_derivative_cached(
                    shells.map(Shell::center),
                    shells.map(Shell::l),
                    exps,
                    steps,
                    &eval,
                    &mut cache,
                );
                for (sum, v) in dest.iter_mut().zip(block) {
                    *sum += coeff * v;
                }
            }
        }
    }
    for (targets, values) in terms.into_values().zip(contracted) {
        for (row, w) in targets {
            for (sum, &v) in out[row].iter_mut().zip(&values) {
                *sum += w * v;
            }
        }
    }
    Ok(())
}
