//! Bounded source translations for molecular potential grids.
use super::solid::Solid;
use super::{
    build_harmonic_moments, hermite_count, hermite_idx, tri_idx, CenterGroup, HarmonicMoments,
};

const ORDER: usize = super::MAX_PAIR_ORDER;
const ABSOLUTE_ERROR: f64 = 1e-13;
// Each expansion stores (L + 1)^2 harmonic coefficients. Space for prefix
// expansions therefore grows at most linearly with the number of sources.
const PREFIX_STRIDE: usize = (ORDER + 1) * (ORDER + 1);
const LEAF_ORDER: usize = 4;
const LEAF_CAPACITY: usize = (LEAF_ORDER + 1) * (LEAF_ORDER + 1);
// A spin-summed point potential and its two separately contracted spin
// channels must agree within 2e-14. Reserve room for all three tail errors.
pub(super) const GAUSSIAN_ERROR: f64 = 8.0 * f64::EPSILON;
pub(super) const LOCAL_ERROR: f64 = 5e-14;

/// Bound the omitted upper tail of each Boys integral after contraction.
/// For T > m, substitution y = t² - 1 bounds the tail from 1 to infinity
/// by exp(-T) / (2 (T - m)). Each paired derivative removes two factors
/// of the displacement. Counting all pairings bounds every Cartesian axis.
pub(super) fn gaussian_cutoff(p: f64, weights: &[f64], order: usize, budget: f64) -> f64 {
    let original = super::t_asymptotic(order);
    let mut norms = [0.0; super::MAX_PAIR_ORDER + 1];
    for (l, norm) in norms.iter_mut().enumerate().take(order + 1) {
        let start = if l == 0 { 0 } else { hermite_count(l - 1) };
        *norm = weights[start..hermite_count(l)]
            .iter()
            .map(|x| x.abs())
            .sum::<f64>()
            * (2.0 * p).sqrt().powi(l as i32);
    }
    let mut powers = [0.0; super::MAX_PAIR_ORDER + 1];
    for (l, &norm) in norms.iter().enumerate().take(order + 1) {
        let mut pairs = 1.0;
        for j in 0..=l / 2 {
            let degree = l - 2 * j;
            powers[degree] += norm * pairs;
            pairs *= (degree * degree.saturating_sub(1)) as f64 / (2 * (j + 1)) as f64;
        }
    }
    // Every T^(j/2) exp(-T) term decreases above order + 1. Bisection
    // keeps a proven earlier cutoff when one exists. Otherwise the old
    // cutoff preserves the original Gaussian far-field convention.
    let mut low = (order + 1) as f64;
    let mut high = original;
    for _ in 0..10 {
        let t = 0.5 * (low + high);
        let r = (2.0 * t).sqrt();
        let polynomial = powers[..=order]
            .iter()
            .rev()
            .fold(0.0, |sum, w| sum * r + w);
        let bound = polynomial * (-t).exp() / (2.0 * (t - order as f64));
        if bound <= budget {
            high = t;
        } else {
            low = t;
        }
    }
    high
}

#[derive(Debug)]
pub(super) struct GridExpansion {
    anchors: Vec<Anchor>,
    ranks: Vec<usize>,
}

#[derive(Debug)]
struct Anchor {
    center: [f64; 3],
    prefixes: Vec<Prefix>,
    blocks: Vec<Cell>,
}

#[derive(Debug)]
struct Cell {
    center: [f64; 3],
    radius_squared: f64,
    moments: Option<HarmonicMoments>,
    solid: Option<Solid>,
    children: Children,
    first_rank: usize,
    last_rank: usize,
}

#[derive(Debug)]
enum Children {
    Sources(Box<[usize]>),
    Split(Box<[Cell; 2]>),
}

#[derive(Debug)]
struct Prefix {
    radius_squared: f64,
    count: usize,
    moments: Option<HarmonicMoments>,
    solid: Option<Solid>,
}

pub(super) enum Contribution<'a> {
    Far([f64; 3], &'a HarmonicMoments, Option<&'a Solid>),
    Near(&'a CenterGroup),
}

fn norm(v: [f64; 3]) -> f64 {
    v[0].hypot(v[1]).hypot(v[2])
}

pub(super) fn coefficients(h: &HarmonicMoments, mut visit: impl FnMut([usize; 3], f64)) {
    for d in 0..=h.order {
        for u in 0..=d {
            visit([d - u, u, 0], h.h0[tri_idx(d - u, u)]);
            if d < h.order {
                visit([d - u, u, 1], h.h1[tri_idx(d - u, u)]);
            }
        }
    }
}

// A derivative of order m of 1/r along unit vectors has magnitude at most
// m! / r^(m+1). This follows by differentiating the azimuthal average of
// 1/(r + w·x), where w is the radial unit vector plus i times a transverse
// unit vector. For any real unit direction v, |w·v| <= 1.
//
// Taylor's remainder along the translation of length a is thus bounded by
// |h_m| (L+1)! a^(L+1-m) / ((L+1-m)! (r-a)^(L+2)).
fn acceptance_radius(group: &CenterGroup, shift: f64, budget: f64) -> f64 {
    let order = ORDER;
    let mut radius = (group.t_cut / group.p_min).sqrt().max(seed_radius(order));
    if let Some(h) = &group.far {
        if h.order > order {
            return f64::INFINITY;
        }
        let mut norms = [0.0; ORDER + 1];
        coefficients(h, |[x, y, z], w| norms[x + y + z] += w.abs());
        if shift > 0.0 {
            let log_shift = shift.ln();
            let log_budget = (budget / (h.order + 1) as f64).ln();
            let mut factorial_ratio: f64 = 1.0;
            for (m, weight) in norms.into_iter().enumerate().take(h.order + 1) {
                if weight > 0.0 {
                    let log_bound =
                        weight.ln() + factorial_ratio.ln() + (order + 1 - m) as f64 * log_shift
                            - log_budget;
                    radius = radius.max((log_bound / (order + 2) as f64).exp());
                }
                factorial_ratio *= (order + 1 - m) as f64;
            }
        }
    }
    (shift + radius) * (1.0 + 16.0 * f64::EPSILON)
}

pub(super) fn seed_radius(order: usize) -> f64 {
    // The order-L Laplace seed is (2L-1)!! / r^(2L+1).
    let odd_factorial = (1..=order).fold(1., |f, n| f * (2 * n - 1) as f64);
    2. * (odd_factorial / f64::MAX).powf(1. / (2 * order + 1) as f64)
}

fn translate_order(sum: &mut [f64], h: &HarmonicMoments, delta: [f64; 3], order: usize) {
    let powers = delta.map(|d| {
        let mut v = [1.0; ORDER + 1];
        for n in 1..=order {
            v[n] = v[n - 1] * d / n as f64;
        }
        v
    });
    coefficients(h, |[x, y, z], w| {
        if w == 0.0 {
            return;
        }
        let n = order - x - y - z;
        for i in 0..=n {
            for j in 0..=n - i {
                let coeff = w * powers[0][i] * powers[1][j];
                for k in 0..=n - i - j {
                    sum[hermite_idx(x + i, y + j, z + k)] += coeff * powers[2][k];
                }
            }
        }
    });
}

impl Cell {
    fn order(count: usize) -> usize {
        if count >= PREFIX_STRIDE {
            ORDER
        } else {
            LEAF_ORDER
        }
    }

    fn allocation_bound(count: usize) -> usize {
        let order = Self::order(count);
        let mut bytes = size_of::<Self>() + (order + 1).pow(2) * size_of::<f64>();
        if order > 4 {
            bytes += super::tri_count(order) * size_of::<[f64; 4]>();
        }
        if count <= LEAF_CAPACITY {
            return bytes.saturating_add(count * size_of::<usize>());
        }
        let mid = count / 2;
        bytes
            .saturating_add(Self::allocation_bound(mid))
            .saturating_add(Self::allocation_bound(count - mid))
    }
    fn retained_bytes(&self) -> usize {
        let coefficients = self
            .moments
            .as_ref()
            .map_or(0, |h| (h.h0.len() + h.h1.len()) * size_of::<f64>());
        coefficients
            + self.solid.as_ref().map_or(0, Solid::bytes)
            + match &self.children {
                Children::Sources(sources) => size_of_val(sources.as_ref()),
                Children::Split(nodes) => {
                    size_of_val(nodes.as_ref())
                        + nodes.iter().map(Self::retained_bytes).sum::<usize>()
                }
            }
    }
    fn build(indices: &mut [usize], groups: &[CenterGroup], ranks: &[usize], budget: f64) -> Self {
        let bounds: [[f64; 2]; 3] = std::array::from_fn(|k| {
            indices
                .iter()
                .fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], &i| {
                    [lo.min(groups[i].center[k]), hi.max(groups[i].center[k])]
                })
        });
        let center = bounds.map(|[lo, hi]| 0.5 * lo + 0.5 * hi);
        let order = Self::order(indices.len());
        let mut sum = vec![0.0; hermite_count(order)];
        let mut gaussian_radius = 0.0_f64;
        let mut shift_max = 0.0_f64;
        let mut tail = 0.0_f64;
        for &i in indices.iter() {
            let g = &groups[i];
            let delta = std::array::from_fn(|k| g.center[k] - center[k]);
            let shift = norm(delta);
            gaussian_radius = gaussian_radius.max(shift + (g.t_cut / g.p_min).sqrt());
            shift_max = shift_max.max(shift);
            if let Some(h) = &g.far {
                if h.order > order {
                    gaussian_radius = f64::INFINITY;
                    break;
                }
                coefficients(h, |power, weight| {
                    if weight == 0.0 {
                        return;
                    }
                    let m = power.iter().sum::<usize>();
                    let permutation = (0..m).fold(1., |f, i| f * (order + 1 - i) as f64);
                    let power = shift.powi((order + 1 - m) as i32);
                    let term = weight.abs() * permutation * power;
                    if shift > 0.0 && (!power.is_normal() || !term.is_normal()) {
                        tail = f64::INFINITY;
                    } else {
                        tail += term;
                    }
                });
                translate_order(&mut sum, h, delta, order);
            }
        }
        // The ratio of consecutive derivative-tail bounds is at most
        // (a/r) (L+2)/(L+2-m). A ratio below one half bounds their sum by
        // twice the first omitted term. Each cell receives its sources' budget.
        let max_degree = indices
            .iter()
            .filter_map(|&i| groups[i].far.as_ref().map(|h| h.order))
            .max()
            .unwrap_or(0)
            .min(order);
        let ratio_guard = 2. * (order + 2) as f64 / (order + 2 - max_degree) as f64;
        let mut radius = gaussian_radius
            .max(shift_max * ratio_guard)
            .max((2. * tail / (indices.len() as f64 * budget)).powf(1. / (order + 2) as f64));
        radius = radius.max(seed_radius(order)) * (1. + 32. * f64::EPSILON);
        let moments = build_harmonic_moments(&mut sum, order, 0.0);
        if !tail.is_finite() || sum.iter().any(|v| !v.is_finite()) {
            radius = f64::INFINITY;
        }
        drop(sum);
        let first_rank = indices.iter().map(|&i| ranks[i]).min().unwrap();
        let last_rank = indices.iter().map(|&i| ranks[i]).max().unwrap();
        let children = if indices.len() <= LEAF_CAPACITY {
            Children::Sources(indices.into())
        } else {
            let axis = (0..3)
                .max_by(|&a, &b| {
                    (bounds[a][1] - bounds[a][0]).total_cmp(&(bounds[b][1] - bounds[b][0]))
                })
                .unwrap();
            let mid = indices.len() / 2;
            indices.select_nth_unstable_by(mid, |&a, &b| {
                groups[a].center[axis]
                    .total_cmp(&groups[b].center[axis])
                    .then(a.cmp(&b))
            });
            let (left, right) = indices.split_at_mut(mid);
            Children::Split(Box::new([
                Self::build(left, groups, ranks, budget),
                Self::build(right, groups, ranks, budget),
            ]))
        };
        let solid = moments
            .as_ref()
            .filter(|h| h.order > 4)
            .and_then(Solid::from_harmonic);
        Self {
            center,
            radius_squared: radius * radius,
            moments,
            solid,
            children,
            first_rank,
            last_rank,
        }
    }

    fn visit<'a>(
        &'a self,
        groups: &'a [CenterGroup],
        ranks: &[usize],
        accepted: usize,
        low: [f64; 3],
        high: [f64; 3],
        visit: &mut impl FnMut(Contribution<'a>),
    ) {
        if self.last_rank < accepted {
            return;
        }
        if self.first_rank >= accepted
            && box_distance_squared(self.center, low, high) > self.radius_squared
        {
            if let Some(h) = &self.moments {
                visit(Contribution::Far(self.center, h, self.solid.as_ref()));
            }
        } else {
            match &self.children {
                Children::Sources(indices) => {
                    for &i in indices.iter() {
                        if ranks[i] >= accepted {
                            if let Some(source) = classify(&groups[i], low, high) {
                                visit(source);
                            }
                        }
                    }
                }
                Children::Split(children) => {
                    for child in children.iter() {
                        child.visit(groups, ranks, accepted, low, high, visit);
                    }
                }
            }
        }
    }
}

impl GridExpansion {
    pub(super) fn prepare(
        groups: &[CenterGroup],
        atoms: &[[f64; 3]],
        workspace: usize,
    ) -> Option<Self> {
        if groups.len() < PREFIX_STRIDE || atoms.is_empty() {
            return None;
        }
        // Counts, bins, source ranks, prefix moments and projection scratch
        // can coexist during construction. All large vectors have exact capacities.
        let per_prefix = size_of::<Prefix>()
            + PREFIX_STRIDE * size_of::<f64>()
            + super::tri_count(ORDER) * size_of::<[f64; 4]>();
        let prefix_count = (groups.len() / PREFIX_STRIDE).saturating_add(atoms.len());
        let peak = groups
            .len()
            .saturating_mul(size_of::<(f64, usize)>() + 2 * size_of::<usize>())
            .saturating_add(prefix_count.saturating_mul(per_prefix))
            .saturating_add(atoms.len().saturating_mul(
                size_of::<usize>() + size_of::<Vec<(f64, usize)>>() + size_of::<Anchor>(),
            ))
            .saturating_add(2 * hermite_count(ORDER) * size_of::<f64>());
        let mut spare = workspace.checked_sub(peak)?;
        let mut counts = vec![0usize; atoms.len()];
        for group in groups {
            counts[group.anchor] += 1;
        }
        if counts.iter().all(|&n| n < PREFIX_STRIDE) {
            return None;
        }
        let budget = ABSOLUTE_ERROR / groups.len() as f64;
        let mut bins = counts
            .into_iter()
            .map(Vec::with_capacity)
            .collect::<Vec<_>>();
        for (index, group) in groups.iter().enumerate() {
            let atom = group.anchor;
            let distance = norm(std::array::from_fn(|k| group.center[k] - atoms[atom][k]));
            bins[atom].push((acceptance_radius(group, distance, budget), index));
        }
        let mut ranks = vec![0usize; groups.len()];
        let anchors = bins
            .into_iter()
            .zip(atoms)
            .map(|(mut bin, &center)| {
                bin.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                for (rank, &(_, i)) in bin.iter().enumerate() {
                    ranks[i] = rank;
                }
                let mut prefixes = Vec::with_capacity(bin.len().div_ceil(PREFIX_STRIDE));
                let mut sum = vec![0.0; hermite_count(ORDER)];
                if bin.len() >= PREFIX_STRIDE {
                    for (offset, &(radius, index)) in bin.iter().enumerate() {
                        if !radius.is_finite() {
                            break;
                        }
                        let group = &groups[index];
                        if let Some(h) = &group.far {
                            translate_order(
                                &mut sum,
                                h,
                                std::array::from_fn(|k| group.center[k] - center[k]),
                                ORDER,
                            );
                        }
                        let count = offset + 1;
                        if count % PREFIX_STRIDE == 0 || count == bin.len() {
                            let mut projected = sum.clone();
                            let moments = build_harmonic_moments(&mut projected, ORDER, 0.0);
                            if projected.iter().any(|v| !v.is_finite()) {
                                break;
                            }
                            prefixes.push(Prefix {
                                radius_squared: radius * radius,
                                count,
                                solid: moments
                                    .as_ref()
                                    .filter(|h| h.order > 4)
                                    .and_then(Solid::from_harmonic),
                                moments,
                            });
                        }
                    }
                }
                drop(sum);
                // Bin squared Gaussian radii by powers of two. A diffuse
                // product would otherwise enlarge the radius of a compact cell.
                let extent = |i: usize| (groups[i].t_cut / groups[i].p_min).to_bits() >> 52;
                let mut indices: Vec<_> = bin.iter().map(|v| v.1).collect();
                indices.sort_unstable_by_key(|&i| (extent(i), i));
                let mut bin_count = 0;
                for chunk in indices.chunk_by(|&a, &b| extent(a) == extent(b)) {
                    spare = spare.checked_sub(Cell::allocation_bound(chunk.len()))?;
                    bin_count += 1;
                }
                let mut blocks = Vec::with_capacity(bin_count);
                for chunk in indices.chunk_by_mut(|&a, &b| extent(a) == extent(b)) {
                    blocks.push(Cell::build(chunk, groups, &ranks, budget));
                }
                Some(Anchor {
                    center,
                    prefixes,
                    blocks,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        Some(Self { anchors, ranks })
    }

    pub(super) fn retained_bytes(&self) -> usize {
        let mut bytes = self.anchors.capacity() * size_of::<Anchor>()
            + self.ranks.capacity() * size_of::<usize>();
        for anchor in &self.anchors {
            bytes += anchor.blocks.capacity() * size_of::<Cell>()
                + anchor
                    .blocks
                    .iter()
                    .map(Cell::retained_bytes)
                    .sum::<usize>();
            bytes += anchor.prefixes.capacity() * size_of::<Prefix>();
            for prefix in &anchor.prefixes {
                bytes += prefix.solid.as_ref().map_or(0, Solid::bytes);
                if let Some(h) = &prefix.moments {
                    bytes += (h.h0.len() + h.h1.len()) * size_of::<f64>();
                }
            }
        }
        bytes
    }
}

fn box_distance_squared(center: [f64; 3], low: [f64; 3], high: [f64; 3]) -> f64 {
    let mut squared = 0.0;
    for axis in 0..3 {
        let delta = (low[axis] - center[axis])
            .max(center[axis] - high[axis])
            .max(0.0);
        squared += delta * delta;
    }
    squared
}

pub(super) fn visit_tile<'a>(
    groups: &'a [CenterGroup],
    expansion: Option<&'a GridExpansion>,
    low: [f64; 3],
    high: [f64; 3],
    mut visit: impl FnMut(Contribution<'a>),
) {
    let Some(expansion) = expansion else {
        groups
            .iter()
            .filter_map(|g| classify(g, low, high))
            .for_each(visit);
        return;
    };
    for anchor in &expansion.anchors {
        let mut count = 0;
        let distance = box_distance_squared(anchor.center, low, high);
        let accepted = anchor
            .prefixes
            .partition_point(|p| p.radius_squared < distance);
        if let Some(index) = accepted.checked_sub(1) {
            let prefix = &anchor.prefixes[index];
            count = prefix.count;
            if let Some(h) = &prefix.moments {
                visit(Contribution::Far(anchor.center, h, prefix.solid.as_ref()));
            }
        }
        for cell in &anchor.blocks {
            cell.visit(groups, &expansion.ranks, count, low, high, &mut visit);
        }
    }
}

fn classify(group: &CenterGroup, low: [f64; 3], high: [f64; 3]) -> Option<Contribution<'_>> {
    if group.p_min * box_distance_squared(group.center, low, high) >= group.t_cut {
        group
            .far
            .as_ref()
            .map(|h| Contribution::Far(group.center, h, None))
    } else {
        Some(Contribution::Near(group))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Basis, Shell};

    #[test]
    fn trace_tail_obeys_absolute_budget() {
        // A Cartesian Laplacian has zero harmonic projection. Its finite
        // Gaussian contribution is -2 p exp(-T) in the Hermite convention.
        let mut w = vec![0.; hermite_count(2)];
        for a in [[2, 0, 0], [0, 2, 0], [0, 0, 2]] {
            w[hermite_idx(a[0], a[1], a[2])] = 1.;
        }
        for p in [0.2, 2., 20., 2000.] {
            for weight in [1e-9, 1e-5, 1.] {
                let cutoff = gaussian_cutoff(
                    p,
                    &w.iter().map(|x| x * weight).collect::<Vec<_>>(),
                    2,
                    1e-16,
                );
                if cutoff < super::super::t_asymptotic(2) {
                    assert!(2. * p * weight * (-cutoff).exp() <= 1e-16);
                }
            }
        }
        assert_eq!(
            gaussian_cutoff(1e10, &w, 2, 1e-16),
            super::super::t_asymptotic(2)
        );
    }

    #[test]
    fn density_cache_tracks_basis_and_matrix_values() {
        use std::sync::Arc;
        let basis = Basis::new(vec![Shell::new(0, [0.0; 3], vec![1.0], vec![1.0]).unwrap()]);
        let first = basis.grid_coulomb_potential(&[1.0]);
        let same = basis.grid_coulomb_potential(&[1.0]);
        assert!(Arc::ptr_eq(&first.data, &same.data));
        let changed = basis.grid_coulomb_potential(&[0.5]);
        assert!(!Arc::ptr_eq(&first.data, &changed.data));
        let moved = basis.with_translated_center([0.0; 3], [1.0; 3]);
        let other = moved.grid_coulomb_potential(&[0.5]);
        assert!(!Arc::ptr_eq(&changed.data, &other.data));
        let point = [[0.25, 0.0, 0.0]];
        assert_eq!(first.evaluate(&point)[0], 2.0 * changed.evaluate(&point)[0]);
        assert_ne!(changed.evaluate(&point), other.evaluate(&point));
    }

    #[test]
    fn tight_monopole_avoids_unrepresentable_high_order_seeds() {
        let group = CenterGroup {
            center: [1e-38, 0.0, 0.0],
            anchor: 0,
            p_min: 1e70,
            t_cut: 48.0,
            far: Some(std::sync::Arc::new(HarmonicMoments {
                order: 0,
                norms: [1., 0., 0., 0., 0.],
                h0: Box::new([1.0]),
                h1: Box::new([]),
            })),
            buckets: Box::new([]),
        };
        let radius = acceptance_radius(&group, 1e-38, ABSOLUTE_ERROR);
        assert!(radius > 1e-34);
        assert!((2_027_025.0 / radius.powi(17)).is_finite());
    }

    #[test]
    fn unrepresentable_tail_rejects_source_cell() {
        let groups = [-1e62, 1e62].map(|x| CenterGroup {
            center: [x, 0., 0.],
            anchor: 0,
            p_min: 1.,
            t_cut: 48.,
            far: Some(std::sync::Arc::new(HarmonicMoments {
                order: 1,
                norms: [0., 1e120, 0., 0., 0.],
                h0: Box::new([0., 1e120, 0.]),
                h1: Box::new([0.]),
            })),
            buckets: Box::new([]),
        });
        let cell = Cell::build(&mut [0, 1], &groups, &[0, 1], ABSOLUTE_ERROR / 2.);
        assert!(cell.radius_squared.is_infinite());
    }

    #[test]
    fn translated_grid_prefixes_match_direct_gaussians() {
        let exponents = (0..32).map(|i| 1.0 + 0.19 * i as f64).collect::<Vec<_>>();
        let basis = Basis::new(vec![
            Shell::new(1, [0.1, -0.4, 0.2], exponents.clone(), vec![0.1; 32]).unwrap(),
            Shell::new(2, [0.3, -0.1, 0.0], exponents, vec![0.1; 32]).unwrap(),
        ]);
        let density = (0..basis.nao().pow(2))
            .map(|i| (0.4 * i as f64).cos())
            .collect::<Vec<_>>();
        let mut plan = basis.grid_coulomb_potential(&density);
        plan.prepare_grid_expansions(0);
        assert!(plan.data.grid_expansions.get().is_none());
        plan.prepare_grid_expansions(usize::MAX);
        let anchor = plan
            .data
            .grid_expansions
            .get()
            .unwrap()
            .anchors
            .iter()
            .find(|a| !a.prefixes.is_empty())
            .unwrap();
        let radius = anchor.prefixes[0].radius_squared.sqrt();
        // Each singleton tile exercises its own admission decision.
        for scale in [0.0, 0.999, 1.001, 4.0] {
            let point = [
                anchor.center[0] + radius * scale,
                anchor.center[1],
                anchor.center[2],
            ];
            let mut bounded = [0.0];
            plan.evaluate_grid_block_into(&[point], &mut bounded);
            let exact = plan.evaluate(&[point])[0];
            assert!((bounded[0] - exact).abs() <= ABSOLUTE_ERROR + 1e-14 * exact.abs());
        }
    }
}
