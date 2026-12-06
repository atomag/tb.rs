//! Binary64 McMurchie-Davidson operators for three-center Coulomb integrals.
//!
//! Source pairs:
//!
//! - `ref/gpu4pyscf/gpu4pyscf/lib/gvhf-md/contract_Et.cu`
//! - `ref/gpu4pyscf/gpu4pyscf/lib/gvhf-md/contract_int3c2e.cu`
//! - `ref/gpu4pyscf/gpu4pyscf/lib/gvhf-md/md_indices.cu`
//!
//! This module stores geometry-dependent Hermite expansion matrices once.
//! CPU and device executors can share this immutable plan shape.

use std::collections::BTreeMap;

const SOURCE_PI_FACTOR: f64 = 139.947_346_620_998_9;

/// Return all Cartesian components of one exact angular degree.
#[must_use]
pub fn cartesian_components(l: usize) -> Vec<[usize; 3]> {
    crate::math::am::cart_components_ref(l).to_vec()
}

/// Return all Hermite components through one angular degree.
#[must_use]
pub fn hermite_components(l: usize) -> Vec<[usize; 3]> {
    let mut components = Vec::with_capacity(hermite_count(l));
    for t in 0..=l {
        for u in 0..=l - t {
            for v in 0..=l - t - u {
                components.push([t, u, v]);
            }
        }
    }
    components
}

/// Return the number of Hermite components through one angular degree.
#[must_use]
pub const fn hermite_count(l: usize) -> usize {
    (l + 1) * (l + 2) * (l + 3) / 6
}

fn build_et_axis(li: usize, lj: usize, aij: f64, pa: f64, pb: f64, base: f64) -> Vec<f64> {
    let lij = li + lj;
    let mut values = vec![0.0; (li + 1) * (lj + 1) * (lij + 1)];
    let index = |i: usize, j: usize, t: usize| ((i * (lj + 1) + j) * (lij + 1)) + t;
    values[index(0, 0, 0)] = base;

    for j in 1..=lj {
        values[index(0, j, 0)] = pb * values[index(0, j - 1, 0)] + values[index(0, j - 1, 1)];
        for t in 1..=lij {
            values[index(0, j, t)] =
                j as f64 * values[index(0, j - 1, t - 1)] / (2.0 * aij * t as f64);
        }
    }
    for i in 1..=li {
        values[index(i, 0, 0)] = pa * values[index(i - 1, 0, 0)] + values[index(i - 1, 0, 1)];
        for t in 1..=lij {
            values[index(i, 0, t)] =
                i as f64 * values[index(i - 1, 0, t - 1)] / (2.0 * aij * t as f64);
        }
    }
    for i in 1..=li {
        for j in 1..=lj {
            values[index(i, j, 0)] = pb * values[index(i, j - 1, 0)] + values[index(i, j - 1, 1)];
            for t in 1..=lij {
                values[index(i, j, t)] = (i as f64 * values[index(i - 1, j, t - 1)]
                    + j as f64 * values[index(i, j - 1, t - 1)])
                    / (2.0 * aij * t as f64);
            }
        }
    }
    values
}

/// One retained primitive-pair Hermite expansion.
#[derive(Debug, Clone, PartialEq)]
pub struct PrimitiveEt {
    li: usize,
    lj: usize,
    lij: usize,
    ex: Vec<f64>,
    ey: Vec<f64>,
    ez: Vec<f64>,
}

impl PrimitiveEt {
    /// Bound the Hermite coefficient one-norm of any Cartesian product.
    pub(crate) fn coefficient_bound(&self) -> f64 {
        [&self.ex, &self.ey, &self.ez]
            .into_iter()
            .map(|axis| {
                axis.chunks_exact(self.lij + 1)
                    .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
                    .fold(0., f64::max)
            })
            .product()
    }

    /// The x and y axes agree for coincident products with the same exponent sum.
    /// The z axis carries the primitive contraction coefficient.
    pub(crate) fn add_coincident(&mut self, other: &Self) {
        debug_assert_eq!(self.ex, other.ex);
        debug_assert_eq!(self.ey, other.ey);
        for (a, b) in self.ez.iter_mut().zip(&other.ez) {
            *a += b;
        }
    }

    /// Build one source-faithful primitive-pair expansion.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        li: usize,
        lj: usize,
        ai: f64,
        aj: f64,
        ri: [f64; 3],
        rj: [f64; 3],
        ci: f64,
        cj: f64,
    ) -> Self {
        assert!(ai.is_finite() && aj.is_finite() && ai > 0.0 && aj > 0.0);
        let aij = ai + aj;
        let delta = std::array::from_fn::<_, 3, _>(|axis| rj[axis] - ri[axis]);
        let pa = delta.map(|value| value * aj / aij);
        let pb: [f64; 3] = std::array::from_fn(|axis| pa[axis] - delta[axis]);
        let distance2 = delta.iter().map(|value| value * value).sum::<f64>();
        let coefficient = (-(ai * aj / aij) * distance2).exp() * ci * cj;
        Self::from_product(li, lj, aij, pa, pb, coefficient)
    }

    /// Build an expansion from retained Gaussian-product data.
    #[must_use]
    pub fn from_product(
        li: usize,
        lj: usize,
        exponent: f64,
        pa: [f64; 3],
        pb: [f64; 3],
        coefficient: f64,
    ) -> Self {
        let lij = li + lj;
        Self {
            li,
            lj,
            lij,
            ex: build_et_axis(li, lj, exponent, pa[0], pb[0], 1.0),
            ey: build_et_axis(li, lj, exponent, pa[1], pb[1], 1.0),
            ez: build_et_axis(li, lj, exponent, pa[2], pb[2], coefficient),
        }
    }

    /// Return the Hermite order of this pair.
    #[must_use]
    pub const fn order(&self) -> usize {
        self.lij
    }

    /// Return resident bytes held by the three factorized axes.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        (self.ex.capacity() + self.ey.capacity() + self.ez.capacity()) * std::mem::size_of::<f64>()
    }

    #[inline]
    fn axis(&self, values: &[f64], i: usize, j: usize, t: usize) -> f64 {
        values[((i * (self.lj + 1) + j) * (self.lij + 1)) + t]
    }

    /// Apply `E` to one Cartesian pair vector.
    #[must_use]
    pub fn forward(&self, cartesian: &[f64]) -> Vec<f64> {
        let mut output = vec![0.0; hermite_count(self.lij)];
        self.forward_into(cartesian, &mut output);
        output
    }

    /// Apply `E` without allocating output storage.
    pub fn forward_into(&self, cartesian: &[f64], output: &mut [f64]) {
        let i_components = crate::math::am::cart_components_ref(self.li);
        let j_components = crate::math::am::cart_components_ref(self.lj);
        assert_eq!(cartesian.len(), i_components.len() * j_components.len());
        assert_eq!(output.len(), hermite_count(self.lij));
        let mut hermite = 0usize;
        for t in 0..=self.lij {
            for u in 0..=self.lij - t {
                for v in 0..=self.lij - t - u {
                    let mut value = 0.0;
                    for (i, &[ix, iy, iz]) in i_components.iter().enumerate() {
                        for (j, &[jx, jy, jz]) in j_components.iter().enumerate() {
                            value += self.axis(&self.ex, ix, jx, t)
                                * self.axis(&self.ey, iy, jy, u)
                                * self.axis(&self.ez, iz, jz, v)
                                * cartesian[i * j_components.len() + j];
                        }
                    }
                    output[hermite] = value;
                    hermite += 1;
                }
            }
        }
    }

    /// Apply `E` transpose to one Hermite vector.
    #[must_use]
    pub fn adjoint(&self, hermite: &[f64]) -> Vec<f64> {
        let mut output =
            vec![0.0; crate::math::am::n_cart(self.li) * crate::math::am::n_cart(self.lj)];
        self.adjoint_accumulate(hermite, &mut output);
        output
    }

    /// Add `E` transpose times one Hermite vector to Cartesian output.
    pub fn adjoint_accumulate(&self, hermite_values: &[f64], cartesian: &mut [f64]) {
        assert_eq!(hermite_values.len(), hermite_count(self.lij));
        let i_components = crate::math::am::cart_components_ref(self.li);
        let j_components = crate::math::am::cart_components_ref(self.lj);
        assert_eq!(cartesian.len(), i_components.len() * j_components.len());
        for (i, &[ix, iy, iz]) in i_components.iter().enumerate() {
            for (j, &[jx, jy, jz]) in j_components.iter().enumerate() {
                let mut value = 0.0;
                let mut hermite = 0usize;
                for t in 0..=self.lij {
                    for u in 0..=self.lij - t {
                        for v in 0..=self.lij - t - u {
                            value += self.axis(&self.ex, ix, jx, t)
                                * self.axis(&self.ey, iy, jy, u)
                                * self.axis(&self.ez, iz, jz, v)
                                * hermite_values[hermite];
                            hermite += 1;
                        }
                    }
                }
                cartesian[i * j_components.len() + j] += value;
            }
        }
    }
}

fn build_auxiliary_axis(l: usize, exponent: f64) -> Vec<f64> {
    let side = l + 1;
    let mut values = vec![0.0; side * side];
    let index = |power: usize, hermite: usize| power * side + hermite;
    values[index(0, 0)] = 1.0;
    for power in 1..=l {
        values[index(power, 0)] = values[index(power - 1, 1)];
        for hermite in 1..=l {
            values[index(power, hermite)] = power as f64 * values[index(power - 1, hermite - 1)]
                / (2.0 * exponent * hermite as f64);
        }
    }
    values
}

/// One retained primitive auxiliary Hermite expansion.
#[derive(Debug, Clone, PartialEq)]
pub struct AuxiliaryEt {
    cartesian_components: usize,
    hermite_components: usize,
    cartesian_offsets: Vec<usize>,
    cartesian_hermite_indices: Vec<usize>,
    cartesian_values: Vec<f64>,
    hermite_offsets: Vec<usize>,
    hermite_cartesian_indices: Vec<usize>,
    hermite_values: Vec<f64>,
}

impl AuxiliaryEt {
    /// Build the parity-sparse one-center source transform.
    #[must_use]
    pub fn new(l: usize, exponent: f64, coefficient: f64) -> Self {
        Self::from_components(l, exponent, coefficient, &hermite_components(l))
    }

    pub(crate) fn from_components(
        l: usize,
        exponent: f64,
        coefficient: f64,
        hermite: &[[usize; 3]],
    ) -> Self {
        assert!(exponent.is_finite() && exponent > 0.0);
        assert!(coefficient.is_finite());
        let cartesian = cartesian_components(l);
        let axis = build_auxiliary_axis(l, exponent);
        let axis_at = |power: usize, index: usize| axis[power * (l + 1) + index];
        let mut cartesian_rows = vec![Vec::<(usize, f64)>::new(); cartesian.len()];
        let mut hermite_rows = vec![Vec::<(usize, f64)>::new(); hermite.len()];
        for (cart_index, &[x, y, z]) in cartesian.iter().enumerate() {
            for (hermite_index, &[t, u, v]) in hermite.iter().enumerate() {
                let phase = if (t + u + v) % 2 == 0 { 1.0 } else { -1.0 };
                let value = phase * coefficient * axis_at(x, t) * axis_at(y, u) * axis_at(z, v);
                if value != 0.0 {
                    cartesian_rows[cart_index].push((hermite_index, value));
                    hermite_rows[hermite_index].push((cart_index, value));
                }
            }
        }
        let (cartesian_offsets, cartesian_hermite_indices, cartesian_values) =
            flatten_sparse_rows(&cartesian_rows);
        let (hermite_offsets, hermite_cartesian_indices, hermite_values) =
            flatten_sparse_rows(&hermite_rows);
        Self {
            cartesian_components: cartesian.len(),
            hermite_components: hermite.len(),
            cartesian_offsets,
            cartesian_hermite_indices,
            cartesian_values,
            hermite_offsets,
            hermite_cartesian_indices,
            hermite_values,
        }
    }

    /// Return the Hermite extent.
    #[must_use]
    pub const fn hermite_len(&self) -> usize {
        self.hermite_components
    }

    /// Visit Hermite rows that contain at least one nonzero term.
    pub fn active_hermite_indices(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.hermite_components)
            .filter(|&index| self.hermite_offsets[index] < self.hermite_offsets[index + 1])
    }

    /// Apply the sparse auxiliary transform.
    #[must_use]
    pub fn cartesian_to_hermite(&self, cartesian: &[f64]) -> Vec<f64> {
        let mut output = vec![0.0; self.hermite_components];
        self.cartesian_to_hermite_into(cartesian, &mut output);
        output
    }

    /// Apply the sparse auxiliary transform without allocation.
    pub fn cartesian_to_hermite_into(&self, cartesian: &[f64], output: &mut [f64]) {
        assert_eq!(cartesian.len(), self.cartesian_components);
        assert_eq!(output.len(), self.hermite_components);
        for (hermite, value) in output.iter_mut().enumerate() {
            let begin = self.hermite_offsets[hermite];
            let end = self.hermite_offsets[hermite + 1];
            *value = (begin..end)
                .map(|term| {
                    self.hermite_values[term] * cartesian[self.hermite_cartesian_indices[term]]
                })
                .sum();
        }
    }

    /// Apply the sparse auxiliary adjoint.
    #[must_use]
    pub fn hermite_to_cartesian(&self, hermite: &[f64]) -> Vec<f64> {
        let mut output = vec![0.0; self.cartesian_components];
        self.hermite_to_cartesian_accumulate(hermite, &mut output);
        output
    }

    /// Add the sparse auxiliary adjoint to Cartesian output.
    pub fn hermite_to_cartesian_accumulate(&self, hermite: &[f64], output: &mut [f64]) {
        assert_eq!(hermite.len(), self.hermite_components);
        assert_eq!(output.len(), self.cartesian_components);
        for (cartesian, value) in output.iter_mut().enumerate() {
            let begin = self.cartesian_offsets[cartesian];
            let end = self.cartesian_offsets[cartesian + 1];
            *value += (begin..end)
                .map(|term| {
                    self.cartesian_values[term] * hermite[self.cartesian_hermite_indices[term]]
                })
                .sum::<f64>();
        }
    }

    /// Return resident bytes held by the sparse transform.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        (self.cartesian_offsets.capacity()
            + self.cartesian_hermite_indices.capacity()
            + self.hermite_offsets.capacity()
            + self.hermite_cartesian_indices.capacity())
            * std::mem::size_of::<usize>()
            + (self.cartesian_values.capacity() + self.hermite_values.capacity())
                * std::mem::size_of::<f64>()
    }
}

fn flatten_sparse_rows(rows: &[Vec<(usize, f64)>]) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let terms = rows.iter().map(Vec::len).sum();
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    let mut indices = Vec::with_capacity(terms);
    let mut values = Vec::with_capacity(terms);
    offsets.push(0);
    for row in rows {
        for &(index, value) in row {
            indices.push(index);
            values.push(value);
        }
        offsets.push(indices.len());
    }
    (offsets, indices, values)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HermiteCoulombTerm {
    source_one: usize,
    source_two: Option<usize>,
    coordinate: usize,
    factor: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HermiteCoulombLayer {
    target_count: usize,
    terms: Vec<HermiteCoulombTerm>,
}

/// Workspace for a batch of translated short-range Gaussian fields.
#[derive(Default)]
pub struct ImageSum {
    sum: Vec<f64>,
    radial: Vec<[f64; 4]>,
    scratch: Vec<[f64; 4]>,
    gamma: Vec<[f64; 4]>,
    attenuated: Vec<[f64; 4]>,
    scalar: Vec<f64>,
}

/// One reusable Hermite Coulomb dependency graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HermiteCoulomb {
    order: usize,
    layers: Vec<HermiteCoulombLayer>,
    scratch_width: usize,
}

impl HermiteCoulomb {
    /// Maximum angular order of this recurrence.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Build the source z, y, then x dependency order.
    #[must_use]
    pub fn new(order: usize) -> Self {
        let mut layers = Vec::with_capacity(order);
        for level in 1..=order {
            let previous = hermite_components(level - 1);
            let previous_indices = previous
                .iter()
                .copied()
                .enumerate()
                .map(|(index, power)| (power, index))
                .collect::<BTreeMap<_, _>>();
            let target = hermite_components(level);
            let mut terms = Vec::with_capacity(target.len() - 1);
            for &[t, u, v] in target.iter().skip(1) {
                let (coordinate, power) = if v > 0 {
                    (2usize, v)
                } else if u > 0 {
                    (1usize, u)
                } else {
                    (0usize, t)
                };
                let mut first_power = [t, u, v];
                first_power[coordinate] -= 1;
                let source_one = previous_indices[&first_power];
                let source_two = if power >= 2 {
                    let mut second_power = [t, u, v];
                    second_power[coordinate] -= 2;
                    Some(previous_indices[&second_power])
                } else {
                    None
                };
                terms.push(HermiteCoulombTerm {
                    source_one,
                    source_two,
                    coordinate,
                    factor: power - 1,
                });
            }
            layers.push(HermiteCoulombLayer {
                target_count: target.len(),
                terms,
            });
        }
        Self {
            order,
            scratch_width: hermite_count(order),
            layers,
        }
    }

    /// Keep the transitive dependencies of the contracted output components.
    fn restrict(&mut self, outputs: &mut [usize]) {
        let mut active = vec![vec![true]];
        active.extend(
            self.layers
                .iter()
                .map(|layer| vec![false; layer.target_count]),
        );
        for &index in outputs.iter() {
            active[self.order][index] = true;
        }
        for (level, layer) in self.layers.iter().enumerate().rev() {
            let (lower, upper) = active.split_at_mut(level + 1);
            let sources = &mut lower[level];
            // Position zero holds the radial seed in every compact layer.
            upper[0][0] = true;
            for (term, &needed) in layer.terms.iter().zip(&upper[0][1..]) {
                if needed {
                    sources[term.source_one] = true;
                    if let Some(second) = term.source_two {
                        sources[second] = true;
                    }
                }
            }
        }
        let mut remap = vec![0];
        for (level, layer) in self.layers.iter_mut().enumerate() {
            let mut needed = active[level + 1][1..].iter();
            layer.terms.retain_mut(|term| {
                if !needed.next().unwrap() {
                    return false;
                }
                term.source_one = remap[term.source_one];
                term.source_two = term.source_two.map(|i| remap[i]);
                true
            });
            layer.target_count = layer.terms.len() + 1;
            remap.clear();
            let mut next = 0;
            for &keep in &active[level + 1] {
                remap.push(next);
                next += usize::from(keep);
            }
        }
        self.scratch_width = self
            .layers
            .iter()
            .map(|l| l.target_count)
            .max()
            .unwrap_or(1);
        for i in outputs {
            *i = remap[*i];
        }
    }

    pub(crate) fn node_count(&self) -> usize {
        self.layers.iter().map(|layer| layer.terms.len()).sum()
    }

    /// Evaluate one source Coulomb recurrence.
    #[must_use]
    pub fn evaluate(&self, theta: f64, pq: [f64; 3], prefactor: f64) -> Vec<f64> {
        let mut output = Vec::new();
        let mut workspace = Vec::new();
        let mut gamma = Vec::new();
        self.evaluate_into(
            theta,
            pq,
            prefactor,
            &mut output,
            &mut workspace,
            &mut gamma,
        );
        output
    }

    /// Evaluate one recurrence with reusable output and workspace buffers.
    pub fn evaluate_into(
        &self,
        theta: f64,
        pq: [f64; 3],
        prefactor: f64,
        output: &mut Vec<f64>,
        workspace: &mut Vec<f64>,
        gamma: &mut Vec<f64>,
    ) {
        assert!(theta.is_finite() && theta > 0.0);
        assert!(prefactor.is_finite() && pq.iter().all(|value| value.is_finite()));
        let argument = theta * pq.iter().map(|value| value * value).sum::<f64>();
        gamma.resize(self.order + 1, 0.0);
        crate::math::boys::boys_array(self.order, argument, gamma);
        self.from_radial(theta, pq, prefactor, output, workspace, gamma);
    }

    /// Evaluate the complementary Coulomb kernel directly at finite range.
    pub fn short_range_into(
        &self,
        theta: f64,
        pq: [f64; 3],
        prefactor: f64,
        omega: f64,
        output: &mut Vec<f64>,
        workspace: &mut Vec<f64>,
        gamma: &mut Vec<f64>,
    ) {
        let argument = theta * pq.iter().map(|v| v * v).sum::<f64>();
        gamma.resize(self.order + 1, 0.);
        if omega == 0.0 {
            crate::math::boys::boys_array(self.order, argument, gamma);
        } else {
            crate::math::boys::boys_array_erfc(self.order, argument, theta, omega, gamma);
        }
        self.from_radial(theta, pq, prefactor, output, workspace, gamma);
    }

    /// Sum screened image fields before the contraction with angular functions.
    pub fn sum_short_images<'a>(
        &self,
        theta: f64,
        center: [f64; 3],
        sources: &[[f64; 3]],
        prefactor: f64,
        omega: f64,
        work: &'a mut ImageSum,
    ) -> &'a [f64] {
        let width = self.layers.last().map_or(1, |l| l.target_count);
        work.sum.resize(width, 0.);
        work.sum.fill(0.);
        work.gamma.resize(self.order + 1, [0.; 4]);
        work.attenuated.resize(self.order + 1, [0.; 4]);
        work.scalar.resize(self.order + 1, 0.);
        for chunk in sources.chunks(4) {
            let pq: [[f64; 3]; 4] = std::array::from_fn(|i| {
                std::array::from_fn(|d| center[d] - chunk[i % chunk.len()][d])
            });
            let t = pq.map(|p| theta * p.iter().map(|v| v * v).sum::<f64>());
            crate::math::boys::short_boys_batch(
                self.order,
                t,
                theta,
                omega,
                &mut work.gamma,
                &mut work.attenuated,
                &mut work.scalar,
            );
            let mut scale = prefactor;
            for g in &mut work.gamma {
                for v in g {
                    *v *= scale;
                }
                scale *= -2. * theta;
            }
            self.walk_lanes(pq, &mut work.radial, &mut work.scratch, &work.gamma);
            for (sum, v) in work.sum.iter_mut().zip(&work.radial) {
                *sum += v[..chunk.len()].iter().sum::<f64>();
            }
        }
        &work.sum
    }

    fn from_radial(
        &self,
        theta: f64,
        pq: [f64; 3],
        prefactor: f64,
        output: &mut Vec<f64>,
        workspace: &mut Vec<f64>,
        gamma: &mut [f64],
    ) {
        let mut scale = prefactor;
        for (m, value) in gamma.iter_mut().enumerate() {
            if m > 0 {
                scale *= -2.0 * theta;
            }
            *value *= scale;
        }
        output.resize(1, 0.);
        output[0] = gamma[self.order];
        for (level, layer) in self.layers.iter().enumerate() {
            workspace.resize(layer.target_count, 0.0);
            workspace[0] = gamma[self.order - level - 1];
            for (target, term) in layer.terms.iter().enumerate() {
                let mut value = pq[term.coordinate] * output[term.source_one];
                if let Some(source_two) = term.source_two {
                    value += term.factor as f64 * output[source_two];
                }
                workspace[target + 1] = value;
            }
            std::mem::swap(output, workspace);
        }
    }

    /// Evaluate four independent recurrences in one lane-interleaved walk.
    pub fn evaluate4_into(
        &self,
        theta: [f64; 4],
        pq: [[f64; 3]; 4],
        prefactor: [f64; 4],
        output: &mut Vec<[f64; 4]>,
        workspace: &mut Vec<[f64; 4]>,
        gamma: &mut Vec<[f64; 4]>,
    ) {
        assert!(theta.iter().all(|value| value.is_finite() && *value > 0.0));
        assert!(prefactor.iter().all(|value| value.is_finite()));
        assert!(pq.iter().flatten().all(|value| value.is_finite()));
        self.evaluate_lanes(theta, pq, prefactor, output, workspace, gamma);
        output.truncate(self.layers.last().map_or(1, |l| l.target_count));
        if self.order > 0 {
            workspace.truncate(
                self.layers
                    .iter()
                    .rev()
                    .nth(1)
                    .map_or(1, |l| l.target_count),
            );
        }
        gamma.truncate(self.order + 1);
    }

    /// The geometry plan checks displacement bounds and each distinct radial parameter before use.
    pub(crate) fn evaluate_lanes(
        &self,
        theta: [f64; 4],
        pq: [[f64; 3]; 4],
        prefactor: [f64; 4],
        output: &mut Vec<[f64; 4]>,
        workspace: &mut Vec<[f64; 4]>,
        gamma: &mut Vec<[f64; 4]>,
    ) {
        let argument = std::array::from_fn(|lane| {
            theta[lane] * pq[lane].iter().map(|value| value * value).sum::<f64>()
        });
        if gamma.len() <= self.order {
            gamma.resize(self.order + 1, [0.0; 4]);
        }
        let gamma = &mut gamma[..=self.order];
        crate::math::boys::boys_array4(self.order, argument, gamma);
        let mut scale = prefactor;
        for (m, values) in gamma.iter_mut().enumerate() {
            for lane in 0..4 {
                if m > 0 {
                    scale[lane] *= -2.0 * theta[lane];
                }
                values[lane] *= scale[lane];
            }
        }
        self.walk_lanes(pq, output, workspace, gamma);
    }

    /// Derivatives of 1/r outside the certified Gaussian penetration region.
    pub(crate) fn point_lanes(
        &self,
        pq: [[f64; 3]; 4],
        mass: [f64; 4],
        output: &mut Vec<[f64; 4]>,
        workspace: &mut Vec<[f64; 4]>,
        gamma: &mut Vec<[f64; 4]>,
    ) {
        let inverse = pq.map(|d| d.iter().map(|x| x * x).sum::<f64>().sqrt().recip());
        if gamma.len() <= self.order {
            gamma.resize(self.order + 1, [0.; 4]);
        }
        debug_assert!(inverse.iter().all(|x| x.is_finite()));
        gamma[0] = std::array::from_fn(|k| mass[k] * inverse[k]);
        for m in 1..=self.order {
            gamma[m] = std::array::from_fn(|k| {
                -(2. * m as f64 - 1.) * inverse[k] * inverse[k] * gamma[m - 1][k]
            });
        }
        self.walk_lanes(pq, output, workspace, gamma);
    }

    fn walk_lanes(
        &self,
        pq: [[f64; 3]; 4],
        output: &mut Vec<[f64; 4]>,
        workspace: &mut Vec<[f64; 4]>,
        gamma: &[[f64; 4]],
    ) {
        let axes: [[f64; 4]; 3] = std::array::from_fn(|i| pq.map(|p| p[i]));
        // Each layer overwrites its live prefix. Retain initialized storage between walks.
        if output.len() < self.scratch_width {
            output.resize(self.scratch_width, [0.; 4]);
        }
        if self.order == 0 {
            output[0] = gamma[0];
            return;
        }
        if workspace.len() < self.scratch_width {
            workspace.resize(self.scratch_width, [0.; 4]);
        }
        let (mut source, mut dest) = if self.order % 2 == 0 {
            (output.as_mut_slice(), workspace.as_mut_slice())
        } else {
            (workspace.as_mut_slice(), output.as_mut_slice())
        };
        source[0] = gamma[self.order];
        for (level, layer) in self.layers.iter().enumerate() {
            dest[0] = gamma[self.order - level - 1];
            for (target, term) in dest[1..].iter_mut().zip(&layer.terms) {
                let axis = axes[term.coordinate];
                let first = source[term.source_one];
                *target = if let Some(i) = term.source_two {
                    let second = source[i];
                    std::array::from_fn(|k| axis[k] * first[k] + term.factor as f64 * second[k])
                } else {
                    std::array::from_fn(|k| axis[k] * first[k])
                };
            }
            std::mem::swap(&mut source, &mut dest);
        }
    }
}

/// Return gpu4pyscf's order-zero three-center Coulomb prefactor.
#[must_use]
pub fn source_coulomb_prefactor(pair_exponent: f64, auxiliary_exponent: f64) -> f64 {
    SOURCE_PI_FACTOR
        / (pair_exponent * auxiliary_exponent * (pair_exponent + auxiliary_exponent).sqrt())
}

/// Return the standard prefactor for full primitive-product storage.
///
/// gpu4pyscf uses four times this value with two half-weighted primitive
/// triangles. qc.rs stores the complete orbital and auxiliary products.
#[must_use]
pub fn coulomb_prefactor(pair_exponent: f64, auxiliary_exponent: f64) -> f64 {
    0.25 * source_coulomb_prefactor(pair_exponent, auxiliary_exponent)
}

/// A fixed index map for one `R` contraction class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HermiteConvolution {
    pair_count: usize,
    auxiliary_count: usize,
    combined_indices: Vec<usize>,
}

/// Reusable recurrence and contraction data for one angular class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HermiteClassPlan {
    /// Coulomb recurrence graph for this class.
    pub coulomb: HermiteCoulomb,
    /// Pair and auxiliary Hermite index map for this class.
    pub convolution: HermiteConvolution,
}

impl HermiteClassPlan {
    pub(crate) fn resident_bytes(&self) -> usize {
        size_of::<Self>()
            + self.coulomb.layers.capacity() * size_of::<HermiteCoulombLayer>()
            + self
                .coulomb
                .layers
                .iter()
                .map(|layer| layer.terms.capacity() * size_of::<HermiteCoulombTerm>())
                .sum::<usize>()
            + self.convolution.combined_indices.capacity() * size_of::<usize>()
    }

    /// Build one class plan.
    #[must_use]
    pub fn new(pair_order: usize, auxiliary_order: usize) -> Self {
        Self::from_components(
            pair_order,
            auxiliary_order,
            &hermite_components(auxiliary_order),
        )
    }

    pub(crate) fn from_components(
        pair_order: usize,
        auxiliary_order: usize,
        auxiliary: &[[usize; 3]],
    ) -> Self {
        Self::from_fields(
            pair_order,
            &hermite_components(pair_order),
            auxiliary_order,
            auxiliary,
        )
    }

    pub(crate) fn from_fields(
        pair_order: usize,
        pair: &[[usize; 3]],
        auxiliary_order: usize,
        auxiliary: &[[usize; 3]],
    ) -> Self {
        let mut coulomb = HermiteCoulomb::new(pair_order + auxiliary_order);
        let mut convolution =
            HermiteConvolution::from_fields(pair_order, pair, auxiliary_order, auxiliary);
        coulomb.restrict(&mut convolution.combined_indices);
        Self {
            coulomb,
            convolution,
        }
    }
}

impl HermiteConvolution {
    /// Accumulate independent orbital lanes. Reduce lanes after all batches for this primitive.
    pub(crate) fn contract_pairs(&self, pair: &[[f64; 4]], r: &[[f64; 4]], aux: &mut [[f64; 4]]) {
        for (value, row) in pair
            .iter()
            .zip(self.combined_indices.chunks_exact(self.auxiliary_count))
        {
            for (out, &index) in aux.iter_mut().zip(row) {
                let v = r[index];
                for lane in 0..4 {
                    out[lane] += value[lane] * v[lane];
                }
            }
        }
    }

    /// Broadcast the auxiliary coefficient into the transpose of the same component map.
    pub(crate) fn contract_aux(&self, aux: &[f64], r: &[[f64; 4]], pair: &mut [[f64; 4]]) {
        for (out, row) in pair
            .iter_mut()
            .zip(self.combined_indices.chunks_exact(self.auxiliary_count))
        {
            let mut sum = [0.; 4];
            for (&value, &index) in aux.iter().zip(row) {
                let v = r[index];
                for lane in 0..4 {
                    sum[lane] += value * v[lane];
                }
            }
            for lane in 0..4 {
                out[lane] += sum[lane];
            }
        }
    }

    /// Build one pair-order and auxiliary-order contraction map.
    #[must_use]
    pub fn new(pair_order: usize, auxiliary_order: usize) -> Self {
        Self::from_components(
            pair_order,
            auxiliary_order,
            &hermite_components(auxiliary_order),
        )
    }

    fn from_components(
        pair_order: usize,
        auxiliary_order: usize,
        auxiliary: &[[usize; 3]],
    ) -> Self {
        Self::from_fields(
            pair_order,
            &hermite_components(pair_order),
            auxiliary_order,
            auxiliary,
        )
    }

    fn from_fields(
        pair_order: usize,
        pair: &[[usize; 3]],
        auxiliary_order: usize,
        auxiliary: &[[usize; 3]],
    ) -> Self {
        let combined = hermite_components(pair_order + auxiliary_order)
            .into_iter()
            .enumerate()
            .map(|(index, powers)| (powers, index))
            .collect::<BTreeMap<_, _>>();
        let combined_indices = pair
            .iter()
            .flat_map(|pair_power| {
                auxiliary.iter().map(|auxiliary_power| {
                    combined[&[
                        pair_power[0] + auxiliary_power[0],
                        pair_power[1] + auxiliary_power[1],
                        pair_power[2] + auxiliary_power[2],
                    ]]
                })
            })
            .collect();
        Self {
            pair_count: pair.len(),
            auxiliary_count: auxiliary.len(),
            combined_indices,
        }
    }

    /// Contract a pair Hermite vector into an auxiliary Hermite field.
    pub fn pair_to_auxiliary(&self, pair: &[f64], coulomb: &[f64], auxiliary: &mut [f64]) {
        assert_eq!(pair.len(), self.pair_count);
        assert_eq!(auxiliary.len(), self.auxiliary_count);
        for (auxiliary_index, output) in auxiliary.iter_mut().enumerate() {
            let mut value = 0.0;
            for (pair_index, &pair_value) in pair.iter().enumerate() {
                value += pair_value
                    * coulomb[self.combined_indices
                        [pair_index * self.auxiliary_count + auxiliary_index]];
            }
            *output = value;
        }
    }

    /// Add a pair Hermite vector to an auxiliary Hermite field.
    pub fn pair_to_auxiliary_accumulate(
        &self,
        pair: &[f64],
        coulomb: &[f64],
        auxiliary: &mut [f64],
    ) {
        assert_eq!(pair.len(), self.pair_count);
        assert_eq!(auxiliary.len(), self.auxiliary_count);
        for (auxiliary_index, output) in auxiliary.iter_mut().enumerate() {
            for (pair_index, &pair_value) in pair.iter().enumerate() {
                *output += pair_value
                    * coulomb[self.combined_indices
                        [pair_index * self.auxiliary_count + auxiliary_index]];
            }
        }
    }

    /// Add one pair vector to four lane-major auxiliary fields.
    pub fn pair_to_auxiliary_accumulate4(
        &self,
        pair: &[f64],
        coulomb: &[[f64; 4]],
        auxiliary: &mut [f64],
        lane_stride: usize,
        component_offset: usize,
    ) {
        assert_eq!(pair.len(), self.pair_count);
        assert!(auxiliary.len() >= 4 * lane_stride);
        assert!(component_offset + self.auxiliary_count <= lane_stride);
        for auxiliary_index in 0..self.auxiliary_count {
            for (pair_index, &pair_value) in pair.iter().enumerate() {
                let values = coulomb
                    [self.combined_indices[pair_index * self.auxiliary_count + auxiliary_index]];
                for lane in 0..4 {
                    auxiliary[lane * lane_stride + component_offset + auxiliary_index] +=
                        pair_value * values[lane];
                }
            }
        }
    }

    /// Add an auxiliary Hermite vector to a pair Hermite field.
    pub fn auxiliary_to_pair_accumulate(
        &self,
        auxiliary: &[f64],
        coulomb: &[f64],
        pair: &mut [f64],
    ) {
        assert_eq!(pair.len(), self.pair_count);
        assert_eq!(auxiliary.len(), self.auxiliary_count);
        for (pair_index, output) in pair.iter_mut().enumerate() {
            let begin = pair_index * self.auxiliary_count;
            *output += auxiliary
                .iter()
                .enumerate()
                .map(|(auxiliary_index, &value)| {
                    value * coulomb[self.combined_indices[begin + auxiliary_index]]
                })
                .sum::<f64>();
        }
    }

    /// Add four auxiliary vectors to one pair field in source order.
    pub fn auxiliary4_to_pair_accumulate(
        &self,
        auxiliary: [&[f64]; 4],
        coulomb: &[[f64; 4]],
        pair: &mut [f64],
    ) {
        assert_eq!(pair.len(), self.pair_count);
        assert!(auxiliary
            .iter()
            .all(|values| values.len() == self.auxiliary_count));
        for (pair_index, output) in pair.iter_mut().enumerate() {
            let begin = pair_index * self.auxiliary_count;
            for lane in 0..4 {
                *output += auxiliary[lane]
                    .iter()
                    .enumerate()
                    .map(|(auxiliary_index, &value)| {
                        value * coulomb[self.combined_indices[begin + auxiliary_index]][lane]
                    })
                    .sum::<f64>();
            }
        }
    }
}

/// Evaluate one primitive Cartesian three-center block.
///
/// Output order is `(orbital i, orbital j, auxiliary)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn primitive_three_center_cartesian(
    li: usize,
    lj: usize,
    lp: usize,
    ai: f64,
    aj: f64,
    ap: f64,
    ri: [f64; 3],
    rj: [f64; 3],
    rp: [f64; 3],
    ci: f64,
    cj: f64,
    cp: f64,
) -> Vec<f64> {
    let pair_transform = PrimitiveEt::new(li, lj, ai, aj, ri, rj, ci, cj);
    let auxiliary_transform = AuxiliaryEt::new(lp, ap, cp);
    let pair_exponent = ai + aj;
    let pair_center: [f64; 3] =
        std::array::from_fn(|axis| (ai * ri[axis] + aj * rj[axis]) / pair_exponent);
    let theta = pair_exponent * ap / (pair_exponent + ap);
    let pq: [f64; 3] = std::array::from_fn(|axis| pair_center[axis] - rp[axis]);
    let coulomb =
        HermiteCoulomb::new(li + lj + lp).evaluate(theta, pq, coulomb_prefactor(pair_exponent, ap));
    let convolution = HermiteConvolution::new(li + lj, lp);
    let pair_cartesian = crate::math::am::n_cart(li) * crate::math::am::n_cart(lj);
    let auxiliary_cartesian = crate::math::am::n_cart(lp);
    let mut output = vec![0.0; pair_cartesian * auxiliary_cartesian];
    let mut auxiliary_unit = vec![0.0; auxiliary_cartesian];
    for auxiliary in 0..auxiliary_cartesian {
        auxiliary_unit.fill(0.0);
        auxiliary_unit[auxiliary] = 1.0;
        let auxiliary_h = auxiliary_transform.cartesian_to_hermite(&auxiliary_unit);
        let mut pair_h = vec![0.0; hermite_count(li + lj)];
        convolution.auxiliary_to_pair_accumulate(&auxiliary_h, &coulomb, &mut pair_h);
        let pair_values = pair_transform.adjoint(&pair_h);
        for (pair, value) in pair_values.into_iter().enumerate() {
            output[pair * auxiliary_cartesian + auxiliary] = value;
        }
    }
    output
}
