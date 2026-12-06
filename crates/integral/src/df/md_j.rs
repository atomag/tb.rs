//! Integral-direct Coulomb contractions in the Hermite Gaussian basis.
mod fmm;
mod spans;
use spans::{SpanBuilder, Spans};
mod tree;
use crate::engine::md_eri::{
    coulomb_prefactor, hermite_components, hermite_count, AuxiliaryEt, HermiteClassPlan,
    PrimitiveEt,
};
use crate::spherical::shell_transform_ref;
use crate::{Basis, Shell, ShellKind};

/// Sparse Cartesian transform for one shell in packed AO-pair contractions.
#[derive(Debug)]
pub struct HermiteAxis {
    offset: usize,
    cart: usize,
    rows: Vec<Vec<(usize, f64)>>,
}

impl HermiteAxis {
    pub fn new(shell: &Shell, offset: usize) -> Self {
        let cart = shell.n_cart();
        let matrix = shell_transform_ref(shell);
        let rows = (0..shell.n_func())
            .map(|i| {
                (0..cart)
                    .filter_map(|j| {
                        let v = super::shell_transform_entry(matrix, cart, i, j);
                        (v != 0.0).then_some((j, v))
                    })
                    .collect()
            })
            .collect();
        Self { offset, cart, rows }
    }
}

#[derive(Debug)]
struct Candidate {
    center: [f64; 3],
    exponent: f64,
    transform: PrimitiveEt,
    aux_limit: usize,
}

struct Location {
    order: usize,
    group: usize,
    row: usize,
    center: [f64; 3],
    exponent: f64,
    cutoff: usize,
    near: usize,
}

#[derive(Debug)]
struct Primitive {
    transform: PrimitiveEt,
    field: usize,
    lane: usize,
}

#[derive(Debug)]
struct Group {
    shells: [usize; 2],
    order: usize,
    width: usize,
    bound: f64,
    primitives: Vec<Primitive>,
    initial_count: usize,
    omission_error: f64,
}

/// One SIMD word holds four orbital products of the same Hermite order.
#[derive(Debug)]
struct PairBatch {
    order: usize,
    width: usize,
    field: usize,
    centers: [[f64; 3]; 4],
    mass: [f64; 4],
    exponents: [f64; 4],
    limits: [usize; 4],
    near: usize,
    radial: usize,
    count: usize,
}

#[derive(Debug)]
struct AuxTerm {
    ao: usize,
    component: usize,
    weight: f64,
}
#[derive(Debug)]
struct AuxPrimitive {
    // A point moment has no Gaussian width.
    exponent: Option<f64>,
    radial: usize,
    transform: Box<[AuxTerm]>,
}
#[derive(Debug)]
struct AuxGroup {
    order: usize,
    class: usize,
    width: usize,
    bound: f64,
    center: [f64; 3],
    ao: usize,
    field: usize,
    primitives: Vec<AuxPrimitive>,
}

impl AuxPrimitive {
    fn gaussian_exponent(&self) -> f64 {
        self.exponent.expect("Gaussian auxiliary primitive")
    }
    fn new(s: &Shell, p: usize, powers: &[[usize; 3]]) -> Self {
        let exponent = s.exponents()[p];
        let et = AuxiliaryEt::from_components(s.l(), exponent, s.primitive_coeff(p), powers);
        let rows = shell_transform_ref(s);
        let mut cart = vec![0.; s.n_cart()];
        let mut field = vec![0.; powers.len()];
        let mut transform = Vec::new();
        for ao in 0..s.n_func() {
            for (k, v) in cart.iter_mut().enumerate() {
                *v = super::shell_transform_entry(rows, s.n_cart(), ao, k);
            }
            et.cartesian_to_hermite_into(&cart, &mut field);
            for (component, &weight) in field.iter().enumerate() {
                if weight != 0. {
                    transform.push(AuxTerm {
                        ao,
                        component,
                        weight,
                    });
                }
            }
        }
        Self {
            exponent: Some(exponent),
            radial: 0,
            transform: transform.into_boxed_slice(),
        }
    }
}

#[derive(Default)]
struct Scratch {
    radial: Vec<Radial>,
    values: Vec<[f64; 4]>,
    work: Vec<[f64; 4]>,
    boys: Vec<[f64; 4]>,
    sum: Vec<[f64; 4]>,
}
#[derive(Clone, Copy)]
struct Radial {
    partner: usize,
    theta: [f64; 4],
    prefactor: [f64; 4],
}
impl Scratch {
    fn new(classes: usize) -> Self {
        Self {
            radial: vec![
                Radial {
                    partner: usize::MAX,
                    theta: [0.; 4],
                    prefactor: [0.; 4]
                };
                classes
            ],
            ..Self::default()
        }
    }

    fn evaluate(
        &mut self,
        batch: &PairBatch,
        shell: &AuxGroup,
        rank: usize,
        aux: &AuxPrimitive,
        class: &HermiteClassPlan,
        key: (usize, usize),
    ) {
        let delta = batch
            .centers
            .map(|p| std::array::from_fn(|k| p[k] - shell.center[k]));
        let Some(b) = aux.exponent else {
            class.coulomb.point_lanes(
                delta,
                batch.mass,
                &mut self.values,
                &mut self.work,
                &mut self.boys,
            );
            return;
        };
        let radial = &mut self.radial[key.0];
        if radial.partner != key.1 {
            radial.theta = batch.exponents.map(|a| a * b / (a + b));
            radial.prefactor = batch.exponents.map(|a| coulomb_prefactor(a, b));
            assert!(
                radial.theta.iter().all(|v| v.is_finite() && *v > 0.)
                    && radial.prefactor.iter().all(|v| v.is_finite())
            );
            radial.partner = key.1;
        }
        let prefactor = std::array::from_fn(|k| {
            if rank < batch.limits[k] {
                radial.prefactor[k]
            } else {
                0.
            }
        });
        class.coulomb.evaluate_lanes(
            radial.theta,
            delta,
            prefactor,
            &mut self.values,
            &mut self.work,
            &mut self.boys,
        );
    }
}

/// The near and far operators share one partition. Each orbital batch has one angular class.
#[derive(Debug)]
pub struct HermiteJ {
    fmm: fmm::Fmm,
    pairs: Vec<Group>,
    batches: Vec<PairBatch>,
    near: Vec<[Spans; 2]>,
    by_shell: Vec<Spans>,
    pair_fields: usize,
    aux_fields: usize,
    physical_shells: usize,
    omitted_groups: Vec<(usize, usize, usize)>,
    aux: Vec<AuxGroup>,

    pair_classes: usize,
    aux_classes: usize,
    orbital_axes: Vec<HermiteAxis>,
    traces: Vec<OrbitalTrace>,
    classes: Vec<Vec<HermiteClassPlan>>,
    npair: usize,
    naux: usize,
    tau: f64,
    active_triples: usize,
    shared_bytes: usize,
    resident_bytes: usize,
    worker_bytes: usize,
    worker_column: usize,
}

/// Logical and executed work for one angular class and one contraction pass.
#[derive(Debug, Clone, Copy)]
pub struct HermiteClassWork {
    pub pair_order: usize,
    pub aux_order: usize,
    pub shell_screened: u64,
    pub retained: u64,
    /// Gaussian primitives replaced by either box translations or shared point potentials.
    pub far_primitives: u64,
    pub component_products: u64,
    pub packet_walks: u64,
    /// Point-potential walks included in packet_walks.
    pub point_walks: u64,
    /// Minimum walks if each pair could pack its own surviving auxiliaries into four lanes.
    pub auxiliary_walk_floor: u64,
    pub nodes_per_walk: usize,
}

// Outside the Gaussian penetration region, the point potential satisfies Laplace's equation.
// Repeated traces replace each pair of z derivatives by minus the sum of the x and y traces.
fn point_components([x, y, z]: [usize; 3]) -> Vec<([usize; 3], f64)> {
    let n = z / 2;
    let mut weight = if n % 2 == 0 { 1. } else { -1. };
    (0..=n)
        .map(|k| {
            let term = ([x + 2 * k, y + 2 * (n - k), z % 2], weight);
            weight *= (n - k) as f64 / (k + 1) as f64;
            term
        })
        .collect()
}

#[derive(Debug)]
struct OrbitalTrace {
    independent: Vec<usize>,
    dependent: Vec<usize>,
    terms: Vec<(usize, usize, f64)>,
}

impl OrbitalTrace {
    fn new(powers: &[[usize; 3]]) -> Self {
        let mut trace = Self {
            independent: Vec::new(),
            dependent: Vec::new(),
            terms: Vec::new(),
        };
        for (i, &power) in powers.iter().enumerate() {
            if power[2] < 2 {
                trace.independent.push(i);
            } else {
                trace.dependent.push(i);
                for (target, w) in point_components(power) {
                    trace.terms.push((
                        i,
                        powers.binary_search(&target).expect("harmonic component"),
                        w,
                    ));
                }
            }
        }
        trace
    }
    fn fold(&self, row: &mut [[f64; 4]]) {
        for &(src, dst, w) in &self.terms {
            let input = row[src];
            for (out, x) in row[dst].iter_mut().zip(input) {
                *out += w * x;
            }
        }
        for (dst, &src) in self.independent.iter().enumerate() {
            row[dst] = row[src];
        }
    }
    fn adjoint(&self, row: &mut [[f64; 4]]) {
        for (src, &dst) in self.independent.iter().enumerate().rev() {
            row[dst] = row[src];
        }
        for &dst in &self.dependent {
            row[dst] = [0.; 4];
        }
        for &(dst, src, w) in &self.terms {
            let input = row[src];
            for (out, x) in row[dst].iter_mut().zip(input) {
                *out += w * x;
            }
        }
    }
}

impl HermiteJ {
    /// Pre-screen storage for scalar auxiliary primitives and their Hermite fields.
    pub fn auxiliary_bytes(order: usize, primitives: usize) -> usize {
        primitives * (size_of::<AuxPrimitive>() + 8 * hermite_count(order))
    }

    /// Radial scratch for one worker. The larger index set bounds both contraction directions.
    pub fn radial_bytes(classes: usize) -> usize {
        classes.saturating_mul(size_of::<Radial>())
    }

    /// Orbital Schwarz bounds follow the lower shell triangle.
    pub fn new(
        basis: &Basis,
        auxiliary: &Basis,
        bounds: &[f64],
        aux_bounds: &[f64],
        tau: f64,
    ) -> Self {
        Self::with_primitive_bounds(basis, auxiliary, bounds, aux_bounds, tau, &[])
    }

    /// Primitive bounds follow the traversal of `Basis::ri_pair_bounds_with`.
    /// An empty slice requests shell screening alone.
    pub fn with_primitive_bounds(
        basis: &Basis,
        auxiliary: &Basis,
        bounds: &[f64],
        aux_bounds: &[f64],
        tau: f64,
        primitive_bounds: &[f64],
    ) -> Self {
        let shells = basis.shells();
        assert_eq!(bounds.len(), shells.len() * (shells.len() + 1) / 2);
        assert_eq!(aux_bounds.len(), auxiliary.shells().len());
        assert!(tau.is_finite() && tau >= 0.0);
        let max_aux = aux_bounds.iter().copied().fold(0.0, f64::max);
        let axes = |b: &Basis| -> Vec<HermiteAxis> {
            b.shells()
                .iter()
                .zip(b.offsets())
                .map(|(s, o)| HermiteAxis::new(s, o))
                .collect()
        };
        let coefficients: Vec<_> = shells
            .iter()
            .map(crate::integrals::effective_coeffs)
            .collect();
        // A solid harmonic is traceless. Its one-center Hermite expansion has only degree l.
        let layout = |s: &Shell| (s.l(), s.l() >= 2 && s.kind() == ShellKind::Spherical);
        let mut layouts: Vec<_> = auxiliary.shells().iter().map(layout).collect();
        layouts.sort_unstable();
        layouts.dedup();
        let max_aux_order = layouts.last().map_or(0, |k| k.0);
        let mut powers: Vec<Vec<_>> = layouts
            .iter()
            .map(|&(l, spherical)| {
                hermite_components(l)
                    .into_iter()
                    .filter(|p| {
                        let degree = p.iter().sum::<usize>();
                        if spherical {
                            degree == l
                        } else {
                            degree % 2 == l % 2
                        }
                    })
                    .collect()
            })
            .collect();
        let offsets = auxiliary.offsets();
        let mut aux: Vec<_> = auxiliary
            .shells()
            .iter()
            .enumerate()
            .map(|(p, s)| {
                let class = layouts.binary_search(&layout(s)).expect("auxiliary layout");
                AuxGroup {
                    order: s.l(),
                    class,
                    width: powers[class].len(),
                    center: s.center(),
                    ao: offsets[p],
                    field: 0,
                    primitives: (0..s.n_prim())
                        .map(|k| AuxPrimitive::new(s, k, &powers[class]))
                        .collect(),
                    bound: aux_bounds[p],
                }
            })
            .collect();
        aux.sort_by(|a, b| b.bound.total_cmp(&a.bound));
        let mut pairs = Vec::new();
        let mut locations = Vec::new();
        let mut active_triples = 0;
        let mut omitted_groups = Vec::new();
        let mut offset = 0;
        for (i, a) in shells.iter().enumerate() {
            for (j, b) in shells[..=i].iter().enumerate() {
                let bound = bounds[i * (i + 1) / 2 + j];
                let begin = offset;
                offset += a.n_prim() * b.n_prim();
                if bound * max_aux <= tau {
                    continue;
                }
                let mut primitives = Vec::new();
                let shell_limit = aux.partition_point(|a| a.bound * bound > tau);
                active_triples += shell_limit;
                let same_center = a.center() == b.center();
                let mut add = |p: usize, q: usize, ci: f64, cj: f64| {
                    let ai = a.exponents()[p];
                    let aj = b.exponents()[q];
                    let exponent = ai + aj;
                    let center = if same_center {
                        a.center()
                    } else {
                        std::array::from_fn(|k| {
                            (ai * a.center()[k] + aj * b.center()[k]) / exponent
                        })
                    };
                    let norm = if primitive_bounds.is_empty() || tau == 0.0 {
                        f64::INFINITY
                    } else {
                        primitive_bounds[begin + p * b.n_prim() + q]
                    };
                    primitives.push((
                        norm,
                        Candidate {
                            aux_limit: shell_limit,
                            center,
                            exponent,
                            transform: PrimitiveEt::new(
                                a.l(),
                                b.l(),
                                ai,
                                aj,
                                a.center(),
                                b.center(),
                                ci,
                                cj,
                            ),
                        },
                    ));
                };
                if tau == 0.0 {
                    for (p, &ci) in coefficients[i].iter().enumerate() {
                        for (q, &cj) in coefficients[j].iter().enumerate() {
                            add(p, q, ci, cj);
                        }
                    }
                } else {
                    let mut selected = super::PairStore::default();
                    let slot = selected.push_preselected(
                        super::ri_shell_ref(a, &coefficients[i]),
                        super::ri_shell_ref(b, &coefficients[j]),
                        tau * super::RI_PRIMITIVE_PRESELECTION_RATIO,
                    );
                    selected.for_each_primitive(slot, add);
                }
                primitives.sort_by(|a, b| b.0.total_cmp(&a.0));
                let initial_count = primitives.len();
                let mut omission_error = 0.0f64;
                if !primitive_bounds.is_empty() && tau > 0.0 {
                    // The suffix bounds the sum omitted from each contracted integral.
                    // Both passes use this same cutoff for every primitive of an auxiliary shell.
                    let mut suffix = 0.0;
                    for (norm, p) in primitives.iter_mut().rev() {
                        suffix = (suffix + *norm).next_up();
                        p.aux_limit = aux[..shell_limit]
                            .partition_point(|a| (suffix * a.bound.next_up()).next_up() > tau);
                        if p.aux_limit < shell_limit {
                            omission_error = omission_error
                                .max((suffix * aux[p.aux_limit].bound.next_up()).next_up());
                        }
                    }
                }
                if same_center {
                    // Equal exponent sums have identical Cartesian products on this center.
                    // Equal cutoffs preserve the complete forward and adjoint screening masks.
                    primitives.sort_by(|(_, x), (_, y)| {
                        y.aux_limit
                            .cmp(&x.aux_limit)
                            .then_with(|| x.exponent.total_cmp(&y.exponent))
                    });
                    primitives.dedup_by(|(_, next), (_, previous)| {
                        if next.aux_limit != previous.aux_limit
                            || next.exponent != previous.exponent
                        {
                            return false;
                        }
                        previous.transform.add_coincident(&next.transform);
                        true
                    });
                }
                primitives.retain(|(_, p)| p.aux_limit > 0);
                if primitives.is_empty() {
                    if initial_count > 0 {
                        omitted_groups.push((a.l() + b.l(), shell_limit, initial_count));
                    }
                    continue;
                }
                pairs.push(Group {
                    shells: [i, j],
                    order: a.l() + b.l(),
                    width: hermite_count(a.l() + b.l()),
                    bound,
                    primitives: primitives
                        .into_iter()
                        .enumerate()
                        .map(|(row, (_, p))| {
                            locations.push(Location {
                                order: a.l() + b.l(),
                                group: pairs.len(),
                                row,
                                center: p.center,
                                exponent: p.exponent,
                                cutoff: p.aux_limit,
                                near: 0,
                            });
                            Primitive {
                                transform: p.transform,
                                field: 0,
                                lane: 0,
                            }
                        })
                        .collect(),
                    initial_count,
                    omission_error,
                });
            }
        }
        assert!(primitive_bounds.is_empty() || primitive_bounds.len() == offset);
        let max_pair_order = pairs.iter().map(|p| p.order).max().unwrap_or(0);
        let orbital_axes = axes(basis);
        let (fmm, near, owners) =
            fmm::Fmm::new(&pairs, &locations, &orbital_axes, &aux, &powers, tau);
        let physical_shells = aux.len();
        let folded = powers
            .iter()
            .map(|class| {
                class
                    .iter()
                    .copied()
                    .map(point_components)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut point_classes = std::collections::BTreeMap::new();
        for ranks in near.points {
            let center = aux[ranks[0]].center;
            let mut members = ranks.iter().map(|&i| aux[i].class).collect::<Vec<_>>();
            members.sort_unstable();
            members.dedup();
            let class = *point_classes.entry(members.clone()).or_insert_with(|| {
                let mut components = members
                    .iter()
                    .flat_map(|&c| folded[c].iter().flatten().map(|&(p, _)| p))
                    .collect::<Vec<_>>();
                components.sort_unstable();
                components.dedup();
                if let Some(slot) = powers[layouts.len()..]
                    .iter()
                    .position(|v| v == &components)
                {
                    layouts.len() + slot
                } else {
                    let slot = powers.len();
                    powers.push(components);
                    slot
                }
            });
            let width = powers[class].len();
            let order = powers[class].iter().map(|k| k.iter().sum()).max().unwrap();
            let mut moments = std::collections::BTreeMap::new();
            for rank in ranks {
                let shell = &aux[rank];
                for p in &shell.primitives {
                    let mass = fmm::gaussian_mass(p.gaussian_exponent());
                    for t in &p.transform {
                        for &(power, weight) in &folded[shell.class][t.component] {
                            let component = powers[class]
                                .binary_search(&power)
                                .expect("point trace component");
                            *moments.entry((shell.ao + t.ao, component)).or_insert(0.) +=
                                weight * mass * t.weight;
                        }
                    }
                }
            }
            let transform = moments
                .into_iter()
                .filter(|(_, w)| *w != 0.)
                .map(|((ao, component), weight)| AuxTerm {
                    ao,
                    component,
                    weight,
                })
                .collect();
            aux.push(AuxGroup {
                order,
                class,
                width,
                bound: 0.,
                center,
                ao: 0,
                field: 0,
                primitives: vec![AuxPrimitive {
                    exponent: None,
                    radial: 0,
                    transform,
                }],
            });
        }
        for (p, owner) in locations.iter_mut().zip(owners) {
            p.near = owner;
        }
        locations.sort_by_cached_key(|p| {
            (
                p.order,
                p.near,
                std::cmp::Reverse(p.cutoff),
                p.center.map(f64::to_bits),
            )
        });
        let mut batches = Vec::new();
        let mut by_shell = vec![SpanBuilder::default(); aux.len()];
        let mut pair_fields = 0;
        let mut pair_classes = std::collections::BTreeMap::new();
        for group in locations.chunk_by(|a, b| a.order == b.order && a.near == b.near) {
            let order = group[0].order;
            let owner = group[0].near;
            let start = batches.len();
            for rows in group.chunks(4) {
                let centers = std::array::from_fn(|k| rows[k.min(rows.len() - 1)].center);
                let exponents: [f64; 4] =
                    std::array::from_fn(|k| rows[k.min(rows.len() - 1)].exponent);
                let limits = std::array::from_fn(|k| rows.get(k).map_or(0, |p| p.cutoff));
                let next = pair_classes.len();
                let radial = *pair_classes
                    .entry(exponents.map(f64::to_bits))
                    .or_insert(next);
                for (lane, location) in rows.iter().enumerate() {
                    let p = &mut pairs[location.group].primitives[location.row];
                    p.field = pair_fields;
                    p.lane = lane;
                }
                let width = hermite_count(order);
                batches.push(PairBatch {
                    order,
                    width,
                    field: pair_fields,
                    exponents,
                    limits,
                    near: owner,
                    centers,
                    mass: std::array::from_fn(|k| {
                        if k < rows.len() {
                            fmm::gaussian_mass(exponents[k])
                        } else {
                            0.
                        }
                    }),
                    count: rows.len(),
                    radial,
                });
                pair_fields += width;
            }
            for range in near.shells[owner].iter().flat_map(Spans::iter) {
                let (lo, hi) = (range.start, range.end);
                let mut end = batches.len();
                let point = lo >= physical_shells;
                for rank in lo..if point { hi } else { hi.min(group[0].cutoff) } {
                    while !point && end > start && batches[end - 1].limits[0] <= rank {
                        end -= 1;
                    }
                    by_shell[rank]
                        .append(start..end, start > 0 && batches[start - 1].order == order);
                }
            }
        }
        let by_shell = by_shell
            .into_iter()
            .map(SpanBuilder::finish)
            .collect::<Vec<_>>();
        let mut aux_classes = std::collections::BTreeMap::new();
        let mut aux_fields = 0;
        for shell in &mut aux {
            shell.field = aux_fields;
            aux_fields += shell.width * shell.primitives.len();
            for p in &mut shell.primitives {
                if let Some(exponent) = p.exponent {
                    let next = aux_classes.len();
                    p.radial = *aux_classes.entry(exponent.to_bits()).or_insert(next);
                }
            }
        }
        let (pair_classes, aux_classes) = (pair_classes.len(), aux_classes.len());
        // Check both extremes once for every displacement used in a direct recurrence.
        if !locations.is_empty() && !aux.is_empty() {
            for axis in 0..3 {
                fn extent(it: impl Iterator<Item = f64>) -> (f64, f64) {
                    it.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                        assert!(x.is_finite());
                        (lo.min(x), hi.max(x))
                    })
                }
                let (pl, ph) = extent(locations.iter().map(|p| p.center[axis]));
                let (ql, qh) = extent(aux.iter().map(|a| a.center[axis]));
                assert!((ph - ql).is_finite() && (pl - qh).is_finite());
            }
        }
        drop(locations);
        let traces: Vec<_> = (0..=max_pair_order)
            .map(|order| OrbitalTrace::new(&hermite_components(order)))
            .collect();
        let classes: Vec<Vec<_>> = traces
            .iter()
            .enumerate()
            .map(|(order, trace)| {
                let full = hermite_components(order);
                let harmonic = trace
                    .independent
                    .iter()
                    .map(|&i| full[i])
                    .collect::<Vec<_>>();
                powers
                    .iter()
                    .enumerate()
                    .map(|(id, aux)| {
                        let pair = if id < layouts.len() { &full } else { &harmonic };
                        HermiteClassPlan::from_fields(
                            order,
                            pair,
                            aux.iter().map(|k| k.iter().sum()).max().unwrap(),
                            aux,
                        )
                    })
                    .collect()
            })
            .collect();
        let pair_bytes: usize = pairs
            .iter()
            .map(|p| {
                p.primitives.capacity() * size_of::<Primitive>()
                    + p.primitives
                        .iter()
                        .map(|x| x.transform.resident_bytes())
                        .sum::<usize>()
            })
            .sum();
        let aux_bytes: usize = aux
            .iter()
            .map(|a| {
                a.primitives.capacity() * size_of::<AuxPrimitive>()
                    + a.primitives
                        .iter()
                        .map(|p| size_of_val(p.transform.as_ref()))
                        .sum::<usize>()
            })
            .sum();
        let class_bytes: usize = classes
            .iter()
            .flatten()
            .map(HermiteClassPlan::resident_bytes)
            .sum();
        let axis_bytes = orbital_axes
            .iter()
            .map(|axis| {
                size_of::<HermiteAxis>()
                    + axis.rows.capacity() * size_of::<Vec<(usize, f64)>>()
                    + axis
                        .rows
                        .iter()
                        .map(|row| row.capacity() * size_of::<(usize, f64)>())
                        .sum::<usize>()
            })
            .sum::<usize>();
        let resident_bytes = size_of::<Self>()
            + fmm.bytes()
            + traces.capacity() * size_of::<OrbitalTrace>()
            + traces
                .iter()
                .map(|t| {
                    (t.independent.capacity() + t.dependent.capacity()) * size_of::<usize>()
                        + t.terms.capacity() * size_of::<(usize, usize, f64)>()
                })
                .sum::<usize>()
            + batches.capacity() * size_of::<PairBatch>()
            + omitted_groups.capacity() * size_of::<(usize, usize, usize)>()
            + by_shell.capacity() * size_of::<Spans>()
            + by_shell.iter().map(Spans::bytes).sum::<usize>()
            + near.shells.capacity() * size_of::<[Spans; 2]>()
            + near
                .shells
                .iter()
                .flatten()
                .map(Spans::bytes)
                .sum::<usize>()
            + axis_bytes
            + pair_bytes
            + aux_bytes
            + class_bytes
            + classes.capacity() * size_of::<Vec<HermiteClassPlan>>()
            + pairs.capacity() * size_of::<Group>()
            + aux.capacity() * size_of::<AuxGroup>();
        let max_cart = shells.iter().map(Shell::n_cart).max().unwrap_or(1);
        let shared_bytes = resident_bytes
            + fmm.workspace()
            + 8 * (4 * pair_fields
                + aux_fields
                + max_cart * max_cart
                + hermite_count(max_pair_order));
        let worker_column =
            2 * size_of::<[f64; 4]>() * aux.iter().map(|a| a.width).max().unwrap_or(0);
        let worker_bytes = 8
            * (16 * hermite_count(max_pair_order + max_aux_order)
                + 8 * (max_pair_order + max_aux_order + 1))
            + Self::radial_bytes(pair_classes.max(aux_classes));
        Self {
            fmm,
            batches,
            near: near.shells,
            by_shell,
            pair_fields,
            aux_fields,
            physical_shells,
            omitted_groups,
            pairs,
            aux,
            pair_classes,
            aux_classes,
            classes,
            tau,
            npair: basis.nao() * (basis.nao() + 1) / 2,
            naux: auxiliary.nao(),
            orbital_axes,
            traces,
            active_triples,
            shared_bytes,
            resident_bytes,
            worker_bytes,
            worker_column,
        }
    }

    fn direct_shells(
        &self,
        b: &PairBatch,
        limit: usize,
    ) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
        self.near[b.near][0]
            .iter()
            .take_while(move |r| r.start < limit)
            .map(move |r| r.start..r.end.min(limit))
    }
    /// Return retained plan plus one column of shared workspace, and one worker with one column.
    pub fn workspace_bytes(&self) -> (usize, usize) {
        (self.shared_bytes, self.worker_bytes + self.worker_column)
    }

    /// Per-worker auxiliary accumulators grow with the tile width. Shared fields are charged separately.
    pub fn worker_column_bytes(&self) -> usize {
        self.worker_column
    }

    /// Return bytes retained between contractions on this geometry.
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    /// Far box pairs, translation products and one-column assembly and shift products per pass.
    pub fn far_work(&self) -> [usize; 4] {
        self.fmm.work()
    }

    /// Count the admitted primitives and four-lane walks without storing triples.
    pub fn work_counts(&self) -> Vec<HermiteClassWork> {
        let mut rows = Vec::new();
        for (order, classes) in self.classes.iter().enumerate() {
            for class in 0..classes.len() {
                let mut aux_order = 0;
                let mut prefix = vec![0usize];
                let mut width = 0;
                for a in &self.aux {
                    let mut next = *prefix.last().unwrap();
                    if a.class == class {
                        aux_order = a.order;
                        next += a.primitives.len();
                        width = a.width;
                    }
                    prefix.push(next);
                }
                let mut before = self
                    .omitted_groups
                    .iter()
                    .filter(|r| r.0 == order)
                    .map(|&(_, limit, n)| prefix[limit] as u64 * n as u64)
                    .sum::<u64>();
                let mut after = 0;
                for p in self.pairs.iter().filter(|p| p.order == order) {
                    let limit = self.aux[..self.physical_shells]
                        .partition_point(|a| a.bound * p.bound > self.tau);
                    before += prefix[limit] as u64 * p.initial_count as u64;
                }
                let mut retained = 0;
                let mut packet_walks = 0;
                let mut point_walks = 0;
                let mut auxiliary_walk_floor = 0;
                for b in self.batches.iter().filter(|b| b.order == order) {
                    for r in self.near[b.near][1].iter() {
                        point_walks += (prefix[r.end] - prefix[r.start]) as u64;
                    }
                    for lanes in b.limits[..b.count].chunk_by(|a, b| a == b) {
                        let limit = lanes[0];
                        let direct = self
                            .direct_shells(b, limit)
                            .map(|r| prefix[r.end] - prefix[r.start])
                            .sum::<usize>() as u64;
                        let count = lanes.len() as u64;
                        after += prefix[limit] as u64 * count;
                        retained += direct * count;
                        auxiliary_walk_floor += direct.div_ceil(4) * count;
                        if limit == b.limits[0] {
                            packet_walks += direct;
                        }
                    }
                }
                if before != 0 || point_walks != 0 {
                    let far_primitives = after - retained;
                    let weight = if before == 0 {
                        self.traces[order].independent.len()
                    } else {
                        hermite_count(order)
                    } * width;
                    rows.push(HermiteClassWork {
                        pair_order: order,
                        aux_order,
                        shell_screened: before,
                        retained,
                        far_primitives,
                        component_products: weight as u64,
                        packet_walks: packet_walks + point_walks,
                        point_walks,
                        auxiliary_walk_floor,
                        nodes_per_walk: classes[class].coulomb.node_count(),
                    });
                }
            }
        }
        rows
    }

    /// Count shell triples without constructing an incidence mask.
    pub fn screening(&self) -> super::DensityFittingScreeningStats {
        let n = self.orbital_axes.len();
        let total = n * (n + 1) / 2 * self.physical_shells;
        super::DensityFittingScreeningStats {
            shell_triples_total: total,
            shell_triples_skipped: total - self.active_triples,
            tau: self.tau,
        }
    }
}
impl HermiteAxis {
    /// Map a packed lower-triangle AO entry to its Cartesian shell-product components.
    pub fn visit_pair(&self, ket: &Self, mut visit: impl FnMut(usize, usize, f64)) {
        for (mu, left) in self.rows.iter().enumerate() {
            let row = self.offset + mu;
            for (nu, right) in ket.rows.iter().enumerate() {
                let col = ket.offset + nu;
                if col > row {
                    break;
                }
                let index = row * (row + 1) / 2 + col;
                for &(u, x) in left {
                    for &(v, y) in right {
                        visit(index, u * ket.cart + v, x * y);
                    }
                }
            }
        }
    }
}

/// Each worker owns contiguous output segments and one radial workspace.
fn fill_segments<T: Send>(
    out: &mut [T],
    range: std::ops::Range<usize>,
    workers: usize,
    radial: usize,
    offset: &(impl Fn(usize) -> usize + Sync),
    fill: &(impl Fn(usize, &mut [T], &mut Scratch) + Sync),
) {
    if range.is_empty() {
        return;
    }
    let workers = workers.max(1).min(range.len());
    // Each claim transfers an exclusive output slice. The integral loop runs outside the lock.
    let queue = std::sync::Mutex::new((range, out));
    let execute = || {
        let mut scratch = Scratch::new(radial);
        loop {
            let (i, chunk) = {
                let mut cursor = queue.lock().unwrap();
                let Some(i) = cursor.0.next() else { break };
                let width = offset(i + 1) - offset(i);
                let (chunk, rest) = std::mem::take(&mut cursor.1).split_at_mut(width);
                cursor.1 = rest;
                (i, chunk)
            };
            fill(i, chunk, &mut scratch);
        }
    };
    rayon::scope(|scope| {
        for _ in 1..workers {
            scope.spawn(|_| execute());
        }
        execute();
    });
}

impl HermiteJ {
    pub fn rhs(&self, density: &[f64], workers: usize) -> Vec<f64> {
        self.rhs_batch(density, 1, 1, workers)
    }

    /// Apply the transposed integral matrix to packed AO density columns.
    pub fn rhs_batch(&self, density: &[f64], nset: usize, tile: usize, workers: usize) -> Vec<f64> {
        assert!(tile > 0 && nset > 0 && density.len() == self.npair * nset);
        let workers = workers.min(rayon::current_num_threads()).max(1);
        let mut rhs = vec![0.; self.naux * nset];
        let mut aux_fields = vec![0.; self.aux_fields * tile.min(nset)];
        let mut fields = vec![[0.; 4]; self.pair_fields * tile.min(nset)];
        let mut cart = Vec::new();
        let mut row = Vec::new();
        for start in (0..nset).step_by(tile) {
            let count = tile.min(nset - start);
            for g in &self.pairs {
                let [a, b] = g.shells;
                let stride = self.orbital_axes[a].cart * self.orbital_axes[b].cart;
                cart.resize(stride * count, 0.);
                cart.fill(0.);
                self.orbital_axes[a].visit_pair(&self.orbital_axes[b], |ao, k, w| {
                    for (c, &v) in cart
                        .chunks_exact_mut(stride)
                        .zip(&density[ao * nset + start..][..count])
                    {
                        c[k] += w * v;
                    }
                });
                row.resize(g.width, 0.);
                for p in &g.primitives {
                    let base = p.field * count;
                    for (col, c) in cart.chunks_exact(stride).enumerate() {
                        p.transform.forward_into(c, &mut row);
                        for (word, &v) in fields[base + col * g.width..].iter_mut().zip(&row) {
                            word[p.lane] = v;
                        }
                    }
                }
            }
            let offset =
                |rank: usize| self.aux.get(rank).map_or(self.aux_fields, |a| a.field) * count;
            for targets in [
                0..self.physical_shells,
                self.physical_shells..self.aux.len(),
            ] {
                if targets.is_empty() {
                    continue;
                }
                let points = targets.start == self.physical_shells;
                if points {
                    for b in &self.batches {
                        if b.order < 2 || self.near[b.near][1].is_empty() {
                            continue;
                        }
                        for row in
                            fields[b.field * count..][..b.width * count].chunks_exact_mut(b.width)
                        {
                            self.traces[b.order].fold(row);
                        }
                    }
                }
                fill_segments(
                    &mut aux_fields[offset(targets.start)..offset(targets.end)],
                    targets,
                    workers,
                    if points { 0 } else { self.pair_classes },
                    &offset,
                    &|rank, out, scratch| {
                        let a = &self.aux[rank];
                        for (primitive, p) in a.primitives.iter().enumerate() {
                            scratch.sum.resize(count * a.width, [0.; 4]);
                            scratch.sum.fill([0.; 4]);
                            for range in self.by_shell[rank].iter() {
                                let class = &self.classes[self.batches[range.start].order][a.class];
                                for b in &self.batches[range] {
                                    scratch.evaluate(b, a, rank, p, class, (b.radial, p.radial));
                                    for (input, sum) in fields[b.field * count..]
                                        .chunks_exact(b.width)
                                        .zip(scratch.sum.chunks_exact_mut(a.width))
                                    {
                                        class.convolution.contract_pairs(
                                            input,
                                            &scratch.values,
                                            sum,
                                        );
                                    }
                                }
                            }
                            for (dst, sum) in out[primitive * count * a.width..]
                                .iter_mut()
                                .zip(&scratch.sum)
                            {
                                *dst = sum.iter().sum();
                            }
                        }
                    },
                );
            }
            for a in &self.aux {
                for (i, p) in a.primitives.iter().enumerate() {
                    let base = (a.field + i * a.width) * count;
                    for t in &p.transform {
                        for col in 0..count {
                            rhs[(a.ao + t.ao) * nset + start + col] +=
                                t.weight * aux_fields[base + col * a.width + t.component];
                        }
                    }
                }
            }
            self.fmm
                .apply(false, density, &mut rhs, nset, start, count, workers);
        }
        rhs
    }

    pub fn project(&self, coeff: &[f64], workers: usize) -> Vec<f64> {
        self.project_batch(coeff, 1, 1, workers)
    }

    /// Apply the integral matrix using the same pair lanes and near ownership as the density pass.
    pub fn project_batch(
        &self,
        coeff: &[f64],
        nset: usize,
        tile: usize,
        workers: usize,
    ) -> Vec<f64> {
        assert!(tile > 0 && nset > 0 && coeff.len() == self.naux * nset);
        let workers = workers.min(rayon::current_num_threads()).max(1);
        let mut packed = vec![0.; self.npair * nset];
        let mut aux_fields = vec![0.; self.aux_fields * tile.min(nset)];
        let mut fields = vec![[0.; 4]; self.pair_fields * tile.min(nset)];
        let mut cart = Vec::new();
        let mut row = Vec::new();
        for start in (0..nset).step_by(tile) {
            let count = tile.min(nset - start);
            aux_fields[..self.aux_fields * count].fill(0.);
            for a in &self.aux {
                for (i, p) in a.primitives.iter().enumerate() {
                    let base = (a.field + i * a.width) * count;
                    for t in &p.transform {
                        for (col, &v) in coeff[(a.ao + t.ao) * nset + start..][..count]
                            .iter()
                            .enumerate()
                        {
                            aux_fields[base + col * a.width + t.component] += t.weight * v;
                        }
                    }
                }
            }
            let offset =
                |i: usize| self.batches.get(i).map_or(self.pair_fields, |b| b.field) * count;
            fill_segments(
                &mut fields[..self.pair_fields * count],
                0..self.batches.len(),
                workers,
                self.aux_classes,
                &offset,
                &|id, out, scratch| {
                    let b = &self.batches[id];
                    out.fill([0.; 4]);
                    let mut contract = |range: std::ops::Range<usize>, out: &mut [[f64; 4]]| {
                        for rank in range {
                            let a = &self.aux[rank];
                            let class = &self.classes[b.order][a.class];
                            for (i, p) in a.primitives.iter().enumerate() {
                                scratch.evaluate(b, a, rank, p, class, (p.radial, b.radial));
                                let base = (a.field + i * a.width) * count;
                                for (input, pair) in aux_fields[base..]
                                    .chunks_exact(a.width)
                                    .zip(out.chunks_exact_mut(b.width))
                                {
                                    class.convolution.contract_aux(input, &scratch.values, pair);
                                }
                            }
                        }
                    };
                    if !self.near[b.near][1].is_empty() {
                        for range in self.near[b.near][1].iter() {
                            contract(range, out);
                        }
                        if b.order >= 2 {
                            for row in out.chunks_exact_mut(b.width) {
                                self.traces[b.order].adjoint(row);
                            }
                        }
                    }
                    for range in self.direct_shells(b, b.limits[0]) {
                        contract(range, out);
                    }
                },
            );
            for g in &self.pairs {
                let [a, b] = g.shells;
                let stride = self.orbital_axes[a].cart * self.orbital_axes[b].cart;
                cart.resize(stride * count, 0.);
                cart.fill(0.);
                row.resize(g.width, 0.);
                for p in &g.primitives {
                    let base = p.field * count;
                    for (c, word) in cart
                        .chunks_exact_mut(stride)
                        .zip(fields[base..].chunks_exact(g.width))
                    {
                        for (v, x) in row.iter_mut().zip(word) {
                            *v = x[p.lane];
                        }
                        p.transform.adjoint_accumulate(&row, c);
                    }
                }
                self.orbital_axes[a].visit_pair(&self.orbital_axes[b], |ao, k, w| {
                    for (v, c) in packed[ao * nset + start..][..count]
                        .iter_mut()
                        .zip(cart.chunks_exact(stride))
                    {
                        *v += w * c[k];
                    }
                });
            }
            self.fmm
                .apply(true, coeff, &mut packed, nset, start, count, workers);
        }
        packed
    }
}
