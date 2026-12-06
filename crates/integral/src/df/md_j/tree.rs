//! Dual spatial tree over primitive product centers and auxiliary shells.
use super::fmm::{factorial, gaussian_mass, kernel_bytes};
use super::{AuxGroup, Group, HermiteAxis, Location};
use std::ops::Range;

#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub exponent: f64,
    pub norm: f64,
    pub ranks: [usize; 2],
    pub order: usize,
    pub class: Option<usize>,
    pub work: usize,
    pub(super) walks: usize,
    // Maximum error from the omitted primitive suffix of any contributing shell pair.
    omission: f64,
}
impl Bounds {
    fn empty() -> Self {
        Self {
            lo: [f64::INFINITY; 3],
            hi: [f64::NEG_INFINITY; 3],
            exponent: f64::INFINITY,
            norm: 0.,
            ranks: [usize::MAX, 0],
            order: 0,
            class: None,
            work: 0,
            walks: 0,
            omission: 0.,
        }
    }
    fn include(&mut self, b: &Self) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(b.lo[k]);
            self.hi[k] = self.hi[k].max(b.hi[k]);
        }
        self.exponent = self.exponent.min(b.exponent);
        self.norm = self.norm.max(b.norm);
        self.ranks = [self.ranks[0].min(b.ranks[0]), self.ranks[1].max(b.ranks[1])];
        self.class = if self.walks == 0 || self.class == b.class {
            b.class
        } else {
            None
        };
        self.order = self.order.max(b.order);
        self.work += b.work;
        self.walks += b.walks;
        self.omission = self.omission.max(b.omission);
    }
    fn point(
        center: [f64; 3],
        exponent: f64,
        norm: f64,
        rank: usize,
        order: usize,
        work: usize,
    ) -> Self {
        Self {
            lo: center,
            hi: center,
            exponent,
            norm,
            ranks: [rank; 2],
            order,
            class: Some(order),
            work,
            walks: 1,
            omission: 0.,
        }
    }
    fn center(&self) -> [f64; 3] {
        std::array::from_fn(|i| self.lo[i] + 0.5 * (self.hi[i] - self.lo[i]))
    }
    pub(super) fn product(p: &Location, group: &Group, axes: &[HermiteAxis]) -> Self {
        let weight = group
            .shells
            .iter()
            .map(|&s| {
                axes[s]
                    .rows
                    .iter()
                    .map(|row| row.iter().map(|t| t.1.abs()).sum::<f64>())
                    .fold(0., f64::max)
            })
            .product::<f64>();
        let norm = group.initial_count as f64
            * weight
            * gaussian_mass(p.exponent)
            * group.primitives[p.row].transform.coefficient_bound();
        let mut bounds = Self::point(
            p.center,
            p.exponent,
            norm,
            p.cutoff,
            group.order,
            group.width,
        );
        bounds.omission = group.omission_error;
        bounds
    }

    pub(super) fn auxiliary(shell: &AuxGroup, rank: usize) -> Self {
        let mut b = Self::empty();
        for p in &shell.primitives {
            let norm = p.transform.iter().map(|t| t.weight.abs()).sum::<f64>()
                * gaussian_mass(p.gaussian_exponent())
                * shell.primitives.len() as f64;
            b.include(&Self::point(
                shell.center,
                p.gaussian_exponent(),
                norm,
                rank,
                shell.order,
                shell.width,
            ));
        }
        b.class = Some(shell.class);
        b
    }
}

#[derive(Debug)]
pub(super) struct Node {
    pub bounds: Bounds,
    pub center: [f64; 3],
    pub radius: f64,
    pub span: Range<usize>,
    pub children: Option<[usize; 2]>,
}
pub(super) struct Tree {
    pub nodes: Vec<Node>,
    pub order: Vec<usize>,
}
impl Tree {
    pub(super) fn new(bounds: &[Bounds], products: bool) -> Self {
        let mut tree = Self {
            nodes: Vec::new(),
            order: Vec::with_capacity(bounds.len()),
        };
        if !bounds.is_empty() {
            let mut ids = (0..bounds.len()).collect::<Vec<_>>();
            tree.split(bounds, &mut ids, products);
        }
        tree
    }
    fn split(&mut self, bounds: &[Bounds], ids: &mut [usize], products: bool) -> usize {
        let mut b = Bounds::empty();
        for &i in ids.iter() {
            b.include(&bounds[i]);
        }
        let center = b.center();
        let radius = (0..3)
            .map(|k| {
                (b.hi[k] - center[k])
                    .abs()
                    .max((center[k] - b.lo[k]).abs())
                    .powi(2)
            })
            .sum::<f64>()
            .sqrt();
        let start = self.order.len();
        let axis = (0..3)
            .max_by(|&i, &j| (b.hi[i] - b.lo[i]).total_cmp(&(b.hi[j] - b.lo[j])))
            .unwrap();
        let mid = if b.class.is_none() && (products || radius == 0.) {
            ids.sort_unstable_by_key(|&i| bounds[i].class);
            let key = bounds[ids[ids.len() / 2]].class;
            let inclusive = key == bounds[ids[0]].class;
            Some(ids.partition_point(|&i| {
                bounds[i].class < key || (inclusive && bounds[i].class == key)
            }))
        } else if products && b.ranks[0] != b.ranks[1] {
            // Keep angular packets eligible for the same prefix before spatial subdivision.
            ids.sort_unstable_by_key(|&i| bounds[i].ranks[0]);
            let pivot = bounds[ids[ids.len() / 2]].ranks[0];
            let inclusive = pivot == b.ranks[0];
            Some(ids.partition_point(|&i| {
                bounds[i].ranks[0] < pivot || (inclusive && bounds[i].ranks[0] == pivot)
            }))
        } else if products && ids.len() >= 8 && radius > 0. {
            // Each child can supply complete angular packets. Only the final leaf can contain a partial word.
            let cut = (ids.len() / 8) * 4;
            ids.select_nth_unstable_by(cut, |&i, &j| {
                bounds[i].lo[axis]
                    .total_cmp(&bounds[j].lo[axis])
                    .then_with(|| bounds[i].ranks[0].cmp(&bounds[j].ranks[0]))
            });
            Some(cut)
        } else if !products && b.hi[axis] > b.lo[axis] {
            let median = ids.len() / 2;
            ids.select_nth_unstable_by(median, |&a, &b| {
                bounds[a].center()[axis].total_cmp(&bounds[b].center()[axis])
            });
            let plane = bounds[ids[median]].center()[axis];
            let inclusive = plane == b.lo[axis];
            let mut cut = 0;
            for j in 0..ids.len() {
                let x = bounds[ids[j]].center()[axis];
                if x < plane || (inclusive && x == plane) {
                    ids.swap(cut, j);
                    cut += 1;
                }
            }
            (cut > 0 && cut < ids.len()).then_some(cut)
        } else if !products && ids.len() > 1 && b.ranks[0] != b.ranks[1] {
            // A different cutoff can exclude a remote packet from a common-center expansion.
            let mid = ids.len() / 2;
            ids.select_nth_unstable_by_key(mid, |&i| bounds[i].ranks[0]);
            Some(mid)
        } else {
            None
        };
        let children = if let Some(mid) = mid {
            let (left, right) = ids.split_at_mut(mid);
            Some([
                self.split(bounds, left, products),
                self.split(bounds, right, products),
            ])
        } else {
            ids.sort_unstable();
            self.order.extend_from_slice(ids);
            None
        };
        let id = self.nodes.len();
        self.nodes.push(Node {
            bounds: b,
            center,
            radius,
            span: start..self.order.len(),
            children,
        });
        id
    }
}

// Integrate the absolute differentiated Gaussian tail from sqrt(theta) to infinity.
// The substitution u=s²r² and log(u/t) <= (u-t)/t give the geometric denominator.
fn penetration(degree: usize, t: f64, gap: f64) -> f64 {
    // The largest supported exponent argument is 700. Retain log scale if the
    // monopole underflows before the differentiated terms reach their maximum.
    let log_t = t.ln();
    let log_gap = gap.ln();
    let base = -t - 0.5 * (std::f64::consts::PI.ln() + log_t) - log_gap;
    let step = log_t - log_gap;
    let mut maximum = f64::NEG_INFINITY;
    for k in 0..=degree {
        let mut coefficient = 2f64.powi(k as i32);
        let mut sum = 0.;
        for j in 0..=k / 2 {
            let power = (k - j) as f64 - 0.5;
            sum += coefficient / (1. - power.max(0.) / t);
            let n = (k - 2 * j) as f64;
            coefficient *= n * (n - 1.) / (4. * (j + 1) as f64 * t);
        }
        maximum = maximum.max(sum.ln() + base + k as f64 * step);
    }
    maximum.exp()
}

struct Separation {
    r: f64,
    h: f64,
    gap: f64,
    t: f64,
    degree: usize,
    tolerance: f64,
}
fn separation(a: &Node, b: &Node, tau: f64) -> Option<Separation> {
    if tau == 0. || a.bounds.ranks[0] <= b.bounds.ranks[1] {
        return None;
    }
    let r = (0..3)
        .map(|k| (a.center[k] - b.center[k]).powi(2))
        .sum::<f64>()
        .sqrt()
        * (1. - 16. * f64::EPSILON);
    let h = (a.radius + b.radius) * (1. + 16. * f64::EPSILON);
    let gap = r - h;
    let degree = a.bounds.order + b.bounds.order;
    let t = (gap * gap / (a.bounds.exponent.recip() + b.bounds.exponent.recip())).min(700.);
    let remaining = (tau - a.bounds.omission).next_down();
    if !r.is_finite()
        || !h.is_finite()
        || gap <= 0.
        || t <= (degree as f64).max(1.)
        || remaining <= 0.
    {
        return None;
    }
    let tolerance = remaining / (a.bounds.norm * b.bounds.norm * (1. + 128. * f64::EPSILON));
    Some(Separation {
        r,
        h,
        gap,
        t,
        degree,
        tolerance,
    })
}

pub(super) enum Far {
    Translation(usize),
    Point,
}

pub(super) fn interaction(a: &Node, b: &Node, tau: f64, paid: [Option<usize>; 2]) -> Option<Far> {
    let s = separation(a, b, tau)?;
    let mut tail = None;
    // All auxiliary derivatives at one origin share one point potential.
    let point = b.radius == 0. && {
        let error = penetration(s.degree, s.t, s.gap);
        tail = Some(error);
        error < s.tolerance
    };
    let order = translation_order(a, b, paid, s, point, tail);
    order
        .map(Far::Translation)
        .or_else(|| point.then_some(Far::Point))
}

fn translation_order(
    a: &Node,
    b: &Node,
    paid: [Option<usize>; 2],
    s: Separation,
    point: bool,
    mut penetration_bound: Option<f64>,
) -> Option<usize> {
    let Separation {
        r,
        h,
        gap,
        t,
        degree,
        tolerance,
    } = s;
    let partners = if point { 1 } else { b.bounds.walks };
    let walks = a.bounds.walks.div_ceil(4).saturating_mul(partners);
    // The first omitted monopole term already exceeds the budget at the largest order.
    if (h / r).powi((degree.max(8) + 1) as i32) >= tolerance * r {
        return None;
    }
    // The degree-eight expansion is shared with the GPU model. Higher angular
    // derivatives can still translate exactly about coincident expansion origins.
    for p in degree..=degree.max(8) {
        // Require compression even against one scalar per replaced four-lane recurrence.
        if kernel_bytes(p) >= walks.saturating_mul(size_of::<f64>()) {
            return None;
        }
        let left = if a.radius == 0. { a.bounds.order } else { p };
        let right = if b.radius == 0. { b.bounds.order } else { p };
        let contractions = (0..=left)
            .map(|l| (l + 1) * (l + 2) / 2 * super::hermite_count(right.min(p - l)))
            .sum::<usize>();
        // A node builds shared moments once at the largest requested degree.
        let assembly = |node: &Node, n: usize, existing: Option<usize>| {
            let work = |degree| {
                if node.radius == 0. {
                    node.bounds.work
                } else {
                    super::hermite_count(degree).saturating_mul(node.bounds.work)
                }
            };
            work(n).saturating_sub(existing.map_or(0, work))
        };
        let cost = contractions
            .saturating_add(assembly(a, left, paid[0]))
            .saturating_add(assembly(b, right, paid[1]));
        // Each near packet also forms three displacements, three squares, two sums and a scaled Boys argument.
        let radial = 9usize.saturating_mul(walks);
        // The alternative at a certified center contracts its angular components only once.
        let target_work = if point {
            super::hermite_count(b.bounds.order).min(b.bounds.work)
        } else {
            b.bounds.work
        };
        if cost >= (a.bounds.work.saturating_mul(target_work) / 4).saturating_add(radial) {
            return None;
        }
        let mut error: f64 = 0.;
        if h > 0. {
            for k in 0..=degree {
                let n = p - k + 1;
                let ratio = h / r * (1. + k as f64 / (n + 1) as f64);
                // A mixed derivative of 1/r of order m is bounded by m!/r^(m+1).
                let rest = if ratio >= 1. {
                    f64::INFINITY
                } else {
                    factorial(n + k) / factorial(n) * (h / r).powi(n as i32)
                        / r.powi((k + 1) as i32)
                        / (1. - ratio)
                };
                error = error.max(rest);
            }
        }
        if !(error < tolerance) {
            continue;
        }
        let tail = *penetration_bound.get_or_insert_with(|| penetration(degree, t, gap));
        if !(tail < tolerance) {
            return None;
        }
        if error + tail < tolerance {
            return Some(p);
        }
    }
    None
}
