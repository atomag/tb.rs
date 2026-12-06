//! Four-center Coulomb and exchange for real, row-major AO densities.

#[path = "extent.rs"]
mod extent;
#[path = "multipole.rs"]
mod multipole;
#[path = "screen.rs"]
mod screen;
#[path = "tiles.rs"]
mod tiles;

use super::{EriBuilder, IntegralPlan};
use crate::engine::os_eri::{
    direct_batch, direct_low, low_class, DirectBatch, DirectPairs, ShellRef, Transfer,
};
use crate::integrals::QuartetScratch;
use crate::Basis;
use rayon::prelude::*;
use std::borrow::Cow;

#[derive(Debug)]
struct Pair {
    shells: [usize; 2],
    angular: [usize; 2],
    class: usize,
    slot: usize,
    transfer: Transfer,
    primitives: usize,
    bound: f64,
    extent: extent::Extent,
    moments: std::sync::OnceLock<Vec<f64>>,
}

#[derive(Debug)]
struct Class {
    angular: [usize; 2],
    ranks: Vec<usize>,
}

#[derive(Debug)]
pub(super) struct DirectGeometry {
    products: DirectPairs,
    tiles: tiles::Layout,
    pairs: Vec<Pair>,
    tree: screen::Tree,
    partners: Vec<Vec<usize>>,
    classes: Vec<Class>,
}

fn shell_ref<'a>(builder: &EriBuilder<'a>, i: usize) -> ShellRef<'a> {
    let shell = &builder.shells[i];
    ShellRef {
        center: shell.center(),
        l: shell.l(),
        exps: shell.exponents(),
        coeffs: &builder.plan.eff[i],
    }
}

fn transform_for<'a>(builder: &'a EriBuilder<'_>, i: usize) -> Option<&'a [f64]> {
    // The s and p harmonics use the normalized Cartesian order.
    if builder.shells[i].l() < 2 {
        None
    } else {
        builder.plan.c2s[i].as_deref()
    }
}

impl DirectGeometry {
    fn new(builder: &EriBuilder<'_>) -> Self {
        let mut geometry = Self {
            products: DirectPairs::default(),
            tiles: tiles::Layout::new(builder),
            pairs: Vec::with_capacity(builder.plan.pairs.len()),
            tree: Default::default(),
            partners: Vec::new(),
            classes: Vec::new(),
        };
        let shell = |i| shell_ref(builder, i);
        let norms: Vec<_> = (0..builder.shells.len())
            .map(|i| {
                transform_for(builder, i).map_or(1.0, |t| {
                    t.chunks_exact(builder.shells[i].n_cart())
                        .map(|row| row.iter().map(|x| x.abs()).sum::<f64>())
                        .fold(0.0_f64, f64::max)
                })
            })
            .collect();
        let mut keys = Vec::with_capacity(builder.plan.pairs.len());
        for &(i, j) in &builder.plan.pairs {
            let (a, b) = (shell(i), shell(j));
            let norm = norms[i] * norms[j];
            let slot = geometry.products.push(a, b, i == j, |p, pa, pb, weight| {
                extent::primitive_bound([a.l, b.l], p, [pa, pb], weight, norm)
            });
            let count = geometry.products.len(slot);
            if count == 0 {
                continue;
            }
            let angular = a.l + b.l;
            keys.push((angular, geometry.pairs.len()));
            geometry.pairs.push(Pair {
                shells: [i, j],
                angular: [a.l, b.l],
                class: 0,
                slot,
                transfer: Transfer::new(
                    a.l,
                    b.l,
                    std::array::from_fn(|k| a.center[k] - b.center[k]),
                ),
                primitives: count,
                bound: 0.0,
                extent: extent::Extent::new(a, b, norm),
                moments: Default::default(),
            });
        }
        keys.sort_unstable();
        let mut scratch = SweepScratch::default();
        let mut transform = QuartetScratch::default();
        for entries in keys.chunk_by(|a, b| a.0 == b.0) {
            for group in entries.chunks(4) {
                let mut batch = Batch::default();
                for &(_, id) in group {
                    batch.entries[batch.len] = Candidate {
                        p: id,
                        q: id,
                        ..Candidate::default()
                    };
                    batch.len += 1;
                }
                geometry.block_batch(&batch.entries[..batch.len], false, &mut scratch);
                for (&(_, id), block) in group.iter().zip(&scratch.blocks) {
                    let pair = &mut geometry.pairs[id];
                    let [i, j] = pair.shells;
                    let shells = [i, j, i, j];
                    let dims = shells.map(|s| builder.shells[s].n_cart());
                    let matrices = shells.map(|s| transform_for(builder, s));
                    transform.block.clear();
                    transform.block.extend_from_slice(block);
                    transform.transform(dims, &matrices);
                    let width = builder.plan.nfunc[i] * builder.plan.nfunc[j];
                    pair.bound = (0..width)
                        .map(|u| transform.block[u * (width + 1)].abs())
                        .fold(0.0, f64::max)
                        .sqrt();
                }
            }
        }
        geometry.pairs.retain(|pair| pair.bound > 0.0);
        geometry
            .pairs
            .sort_unstable_by(|a, b| b.bound.total_cmp(&a.bound).then(a.slot.cmp(&b.slot)));
        geometry.tree = screen::Tree::new(&geometry.pairs);
        geometry.partners = screen::adjacency(&geometry.pairs, builder.shells.len());
        const L: usize = crate::engine::os::MAX_L + 1;
        let mut classes = [[None; L]; L];
        for (rank, pair) in geometry.pairs.iter_mut().enumerate() {
            let [a, b] = pair.angular;
            pair.class = *classes[a][b].get_or_insert_with(|| {
                let index = geometry.classes.len();
                geometry.classes.push(Class {
                    angular: pair.angular,
                    ranks: Vec::new(),
                });
                index
            });
            geometry.classes[pair.class].ranks.push(rank);
        }
        geometry
    }

    fn block_batch(&self, entries: &[Candidate], rys: bool, scratch: &mut SweepScratch) {
        let slots = self.slots(entries);
        let first = entries[0];
        direct_batch(
            &mut scratch.engine,
            &self.products,
            &slots[..entries.len()],
            [first.p, first.q].map(|r| self.pairs[r].transfer.degree),
            rys,
            &mut scratch.classes,
        );
        for (lane, item) in entries.iter().enumerate() {
            self.pairs[item.p].transfer.apply(
                &self.pairs[item.q].transfer,
                &scratch.classes[lane],
                &mut scratch.work,
                &mut scratch.blocks[lane],
            );
        }
    }

    fn slots(&self, entries: &[Candidate]) -> [([usize; 2], f64); 4] {
        let mut slots = [([0; 2], 0.0); 4];
        for (slot, item) in slots.iter_mut().zip(entries) {
            *slot = (
                [self.pairs[item.p].slot, self.pairs[item.q].slot],
                item.cutoff,
            );
        }
        slots
    }
}

#[derive(Default)]
struct SweepScratch {
    engine: DirectBatch,
    classes: [Vec<f64>; 4],
    work: Vec<f64>,
    blocks: [Vec<f64>; 4],
}

#[derive(Clone, Copy, Default)]
struct Candidate {
    p: usize,
    q: usize,
    j: bool,
    k: bool,
    cutoff: f64,
}

#[derive(Default)]
struct Batch {
    entries: [Candidate; 4],
    len: usize,
    used: bool,
}

struct DensityBounds {
    j: Vec<f64>,
    k: Vec<f64>,
    nsh: usize,
    maximum: f64,
}

impl DensityBounds {
    fn new<const S: usize>(plan: &IntegralPlan, spin: [&[f64]; S], total: &[f64]) -> Self {
        let nsh = plan.nfunc.len();
        let mut j_blocks = vec![0.0; nsh * nsh];
        let mut k_blocks = vec![0.0; nsh * nsh];
        let mut maximum = 0.0_f64;
        for &(i, j) in &plan.pairs {
            let mut j_bound = 0.0_f64;
            let mut k_bound = 0.0_f64;
            for a in plan.offs[i]..plan.offs[i] + plan.nfunc[i] {
                for b in plan.offs[j]..plan.offs[j] + plan.nfunc[j] {
                    for ab in [a * plan.nao + b, b * plan.nao + a] {
                        j_bound = j_bound.max(total[ab].abs());
                        if S != 1 {
                            for density in spin {
                                k_bound = k_bound.max(density[ab].abs());
                            }
                        }
                    }
                }
            }
            if S == 1 {
                k_bound = j_bound;
            }
            j_blocks[i * nsh + j] = j_bound;
            j_blocks[j * nsh + i] = j_bound;
            k_blocks[i * nsh + j] = k_bound;
            k_blocks[j * nsh + i] = k_bound;
            maximum = maximum.max((4.0 * j_bound).max(k_bound));
        }
        Self {
            j: j_blocks,
            k: k_blocks,
            nsh,
            maximum,
        }
    }

    fn coulomb(&self, [i, j]: [usize; 2]) -> f64 {
        4.0 * self.direct([i, j])
    }

    fn direct(&self, [i, j]: [usize; 2]) -> f64 {
        self.j[i * self.nsh + j]
    }

    fn exchange(&self, i: usize, j: usize) -> f64 {
        self.k[i * self.nsh + j]
    }

    fn exchange_row(&self, i: usize) -> &[f64] {
        &self.k[i * self.nsh..][..self.nsh]
    }
}

struct Matrices<const S: usize> {
    j: Vec<f64>,
    k: [Vec<f64>; S],
}

struct PackedDensity<'a, const S: usize> {
    j: &'a [f64],
    k: [&'a [f64]; S],
}

impl<const S: usize> Matrices<S> {
    fn new(size: usize) -> Self {
        Self {
            j: vec![0.0; size],
            k: std::array::from_fn(|_| vec![0.0; size]),
        }
    }

    fn merge(mut self, other: Self) -> Self {
        for (target, source) in std::iter::once(&mut self.j)
            .chain(&mut self.k)
            .zip(std::iter::once(other.j).chain(other.k))
        {
            for (x, y) in target.iter_mut().zip(source) {
                *x += y;
            }
        }
        self
    }
}

impl Basis {
    /// Contract J of the summed density and positive K for each supplied spin.
    /// The density blocks use row-major AO order. The threshold applies per term.
    /// A positive threshold also permits multipole J with an absolute truncation
    /// error below 1e-13 Hartree per matrix element.
    ///
    /// # Panics
    /// Requires one or two finite AO matrices, a finite nonnegative threshold and at least one worker.
    pub fn direct_jk<const S: usize>(
        &self,
        spin: [&[f64]; S],
        threshold: f64,
        workers: usize,
    ) -> (Vec<f64>, [Vec<f64>; S]) {
        self.direct_jk_counted(spin, threshold, workers).0
    }

    /// Return J and K with counts of far node pairs and their shell quartets.
    pub fn direct_jk_counted<const S: usize>(
        &self,
        spin: [&[f64]; S],
        threshold: f64,
        workers: usize,
    ) -> ((Vec<f64>, [Vec<f64>; S]), [usize; 2]) {
        let builder = self.eri_builder();
        let size = builder.nao * builder.nao;
        assert!(matches!(S, 1 | 2) && workers > 0 && threshold.is_finite() && threshold >= 0.0);
        assert!(spin
            .iter()
            .all(|d| d.len() == size && d.iter().all(|v| v.is_finite())));
        let sum;
        let total = if S == 1 {
            spin[0]
        } else {
            sum = spin[0]
                .iter()
                .zip(spin[1])
                .map(|(a, b)| a + b)
                .collect::<Vec<_>>();
            &sum
        };
        let bounds = DensityBounds::new(builder.plan, spin, total);
        if bounds.maximum == 0.0 {
            let zero = Matrices::new(size);
            return ((zero.j, zero.k), [0; 2]);
        }
        let geometry = builder
            .plan
            .direct_hf
            .get_or_init(|| DirectGeometry::new(&builder));
        let pairs = &geometry.pairs;
        // The largest eligible ket bound in each canonical row is its diagonal.
        let rows = pairs
            .partition_point(|p| screen::schwarz(p.bound, p.bound, bounds.maximum) >= threshold);
        if rows == 0 {
            let zero = Matrices::new(size);
            return ((zero.j, zero.k), [0; 2]);
        }
        // Bounds decrease in both dimensions. Each rejected ket leaves all
        // later rows, so the complete set of endpoints takes one linear pass.
        let mut end = pairs.len();
        let limits: Vec<_> = pairs[..rows]
            .iter()
            .map(|p| {
                while screen::schwarz(p.bound, pairs[end - 1].bound, bounds.maximum) < threshold {
                    end -= 1;
                }
                end
            })
            .collect();
        let weights = geometry.tree.weights(pairs, &bounds);
        let far = geometry
            .tree
            .far(pairs, &builder, total, &bounds, threshold);
        let neighbors = screen::neighbors(pairs, &geometry.partners, &bounds, threshold);
        let symmetric = spin.iter().all(|d| {
            (0..builder.nao)
                .all(|i| (0..i).all(|j| d[i * builder.nao + j] == d[j * builder.nao + i]))
        });
        // T^T D T and T F T^T move projection outside the quartet sweep.
        let total_tiles = geometry.tiles.pack(builder.plan, total, true);
        let spin_tiles: [Cow<'_, [f64]>; S] = spin.map(|d| {
            if S == 1 && symmetric {
                Cow::Borrowed(total_tiles.as_slice())
            } else {
                Cow::Owned(geometry.tiles.pack(builder.plan, d, symmetric))
            }
        });
        let packed = PackedDensity {
            j: &total_tiles,
            k: std::array::from_fn(|i| spin_tiles[i].as_ref()),
        };
        let workers = workers.min(rayon::current_num_threads()).min(rows).max(1);
        let accumulate = |worker: usize| {
            let mut out = Matrices::new(geometry.tiles.size());
            let mut scratch = SweepScratch::default();
            let classes = geometry.classes.len();
            let mut batches: Vec<_> = (0..2 * classes).map(|_| Batch::default()).collect();
            let mut active = Vec::new();
            let mut seen = vec![0; pairs.len()];
            let mut candidates = Vec::new();
            let mut excluded = screen::Excluded::default();
            let mut scatter = |candidate: Candidate, shells, dims, block: &[f64]| match (
                candidate.j,
                candidate.k,
            ) {
                (true, true) => geometry
                    .tiles
                    .contract::<S, true, true>(shells, dims, block, &packed, &mut out, symmetric),
                (true, false) => geometry
                    .tiles
                    .contract::<S, true, false>(shells, dims, block, &packed, &mut out, symmetric),
                (false, true) => geometry
                    .tiles
                    .contract::<S, false, true>(shells, dims, block, &packed, &mut out, symmetric),
                (false, false) => unreachable!("Screened quartet entered a batch"),
            };
            let mut publish = |batch: &mut Batch, shape, rys: bool| {
                let count = std::mem::take(&mut batch.len);
                let entries = &batch.entries[..count];
                if low_class(shape) {
                    debug_assert!(!rys);
                    let slots = geometry.slots(entries);
                    let transfers = |candidate: Candidate| {
                        [candidate.p, candidate.q].map(|rank| &pairs[rank].transfer)
                    };
                    let mut hrr = [transfers(entries[0]); 4];
                    for (target, &candidate) in hrr.iter_mut().zip(entries).skip(1) {
                        *target = transfers(candidate);
                    }
                    direct_low(
                        &geometry.products,
                        &slots[..count],
                        shape,
                        &hrr,
                        |lane, dims, block| {
                            let candidate = entries[lane];
                            let [i, j] = pairs[candidate.p].shells;
                            let [k, l] = pairs[candidate.q].shells;
                            scatter(candidate, [i, j, k, l], dims, block);
                        },
                    );
                    return;
                }
                geometry.block_batch(entries, rys, &mut scratch);
                for (&candidate, block) in entries.iter().zip(&scratch.blocks) {
                    let [i, j] = pairs[candidate.p].shells;
                    let [k, l] = pairs[candidate.q].shells;
                    let shells = [i, j, k, l];
                    scatter(candidate, shells, geometry.tiles.widths(shells), block);
                }
            };
            for bra_class in &geometry.classes {
                let [a, b] = bra_class.angular;
                let shape = |ket: usize| {
                    let [c, d] = geometry.classes[ket].angular;
                    [a, b, c, d]
                };
                // Carry primitive lanes across bra rows in the same ordered class.
                for &p in bra_class
                    .ranks
                    .iter()
                    .take_while(|&&p| p < rows)
                    .filter(|&&p| p % workers == worker)
                {
                    let bra = &pairs[p];
                    let [i, j] = bra.shells;
                    let bra_density = bounds.direct(bra.shells);
                    let [ki, kj] = [bounds.exchange_row(i), bounds.exchange_row(j)];
                    let ranks = p..limits[p];
                    candidates.clear();
                    geometry.tree.exclude(p, &far, &mut excluded);
                    let mut add = |q| {
                        if seen[q] != p + 1 {
                            seen[q] = p + 1;
                            candidates.push(q);
                        }
                    };
                    geometry.tree.candidates(
                        ranks.clone(),
                        pairs,
                        &bounds,
                        &weights,
                        threshold,
                        &excluded,
                        &mut add,
                    );
                    screen::exchange(
                        ranks,
                        pairs,
                        &geometry.partners,
                        &neighbors,
                        &bounds,
                        threshold,
                        add,
                    );
                    for &q in &candidates {
                        let ket = &pairs[q];
                        let [k, l] = ket.shells;
                        let schwarz = |density| screen::schwarz(bra.bound, ket.bound, density);
                        let j = bra_density.max(bounds.direct(ket.shells));
                        let k = ki[k].max(ki[l]).max(kj[k]).max(kj[l]);
                        let j_bound = 4.0 * j;
                        if schwarz(j_bound.max(k)) < threshold {
                            continue;
                        }
                        let mut do_j = j > 0.0
                            && schwarz(j) >= threshold
                            && !excluded.contains(geometry.tree.position(q));
                        let mut do_k = k > 0.0 && schwarz(k) >= threshold;
                        if !do_j && !do_k {
                            continue;
                        }
                        let gap = bra.extent.inverse_gap(ket.extent);
                        if gap.is_finite() {
                            // Match the tree's density-weighted mass product.
                            let mass =
                                |density| bra.extent.mass * (ket.extent.mass * density) * gap;
                            do_j &= mass(j_bound) >= threshold;
                            do_k &= mass(k) >= threshold;
                        }
                        if !do_j && !do_k {
                            continue;
                        }
                        let density =
                            (if do_j { j_bound } else { 0.0 }).max(if do_k { k } else { 0.0 });
                        let engine = crate::integrals::select_engine(
                            bra.transfer.degree,
                            ket.transfer.degree,
                            bra.primitives * ket.primitives,
                        );
                        let rys = matches!(engine, crate::integrals::Engine::Rys);
                        let class = ket.class + usize::from(rys) * classes;
                        let batch = &mut batches[class];
                        if !batch.used {
                            active.push(class);
                            batch.used = true;
                        }
                        batch.entries[batch.len] = Candidate {
                            p,
                            q,
                            j: do_j,
                            k: do_k,
                            cutoff: threshold
                                / ((density * bra.primitives as f64) * ket.primitives as f64),
                        };
                        batch.len += 1;
                        if batch.len == 4 {
                            publish(batch, shape(ket.class), rys);
                        }
                    }
                }
                for class in active.drain(..) {
                    let batch = &mut batches[class];
                    if batch.len != 0 {
                        publish(batch, shape(class % classes), class >= classes);
                    }
                    batch.used = false;
                }
            }
            out
        };
        let result = if workers == 1 {
            accumulate(0)
        } else {
            (0..workers)
                .into_par_iter()
                .map(accumulate)
                .collect::<Vec<_>>()
                .into_iter()
                .reduce(Matrices::merge)
                .unwrap()
        };
        let mut j = geometry.tiles.unpack(builder.plan, &result.j, true);
        let counts = [far.node_pairs, far.shell_quartets];
        far.publish(&mut j);
        let k = result
            .k
            .map(|values| geometry.tiles.unpack(builder.plan, &values, symmetric));
        ((j, k), counts)
    }
}
