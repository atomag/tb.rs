use super::*;
use crate::engine::os::grid_force::{ForcePair, ForceScratch};

/// A force evaluation shares the same shell ordering as its final SCF grid.
pub struct GridForcePlan<'a> {
    exchange: &'a GridExchangePlan,
    pairs: Vec<ForcePair>,
    bytes: usize,
    scratch: usize,
    transient: usize,
    atoms: &'a [usize],
}

impl GridExchangePlan {
    pub fn force_plan<'a>(&'a self, atoms: &'a [usize], budget: usize) -> GridForcePlan<'a> {
        assert_eq!(atoms.len(), self.basis.shells().len());
        let capacity = self
            .pairs
            .len()
            .min(budget / std::mem::size_of::<ForcePair>());
        let mut pairs = Vec::with_capacity(capacity);
        let mut bytes = pairs.capacity() * std::mem::size_of::<ForcePair>();
        let (scratch, transient_bytes) = ForcePair::workspace(self.basis.shells());
        for idx in 0..capacity {
            if transient_bytes > budget.saturating_sub(bytes) {
                break;
            }
            let pair = self.force_pair(&self.pairs[idx]);
            let size = pair.storage_bytes();
            bytes += size;
            pairs.push(pair);
        }
        bytes -= (pairs.capacity() - pairs.len()) * std::mem::size_of::<ForcePair>();
        pairs.shrink_to_fit();
        GridForcePlan {
            exchange: self,
            pairs,
            bytes,
            scratch,
            transient: transient_bytes,
            atoms,
        }
    }

    fn force_pair(&self, item: &ExchangePair) -> ForcePair {
        let shells = &self.basis.shells();
        ForcePair::new([&shells[item.i], &shells[item.j]], &self.primitives(item))
    }
}

impl GridForcePlan<'_> {
    pub fn storage_bytes(&self) -> usize {
        self.bytes
    }

    pub fn worker_bytes(&self) -> usize {
        self.scratch
            + if self.pairs.len() < self.exchange.pairs.len() {
                self.transient
            } else {
                0
            }
    }

    /// Reserve recurrence scratch before concurrent block evaluation.
    pub fn reserve_workers(&mut self, bytes: usize, workers: usize) {
        while self.bytes + self.worker_bytes() * workers > bytes {
            let Some(pair) = self.pairs.pop() else {
                break;
            };
            let size = pair.storage_bytes();
            self.bytes -= size + std::mem::size_of::<ForcePair>();
        }
        self.pairs.shrink_to_fit();
    }

    /// Contract the value and both center gradients for every spin in one pass.
    /// Fields and actions have point, spin, AO order. Point hosts move with their atoms.
    pub fn contract(
        &self,
        block: &GridExchangeBlock,
        hosts: &[Option<usize>],
        quadrature: &[f64],
        weights: [f64; 2],
        omega: f64,
        scale: f64,
        spins: usize,
        fields: &[f64],
        actions: &mut [f64],
        gradient: &mut [[f64; 3]],
    ) {
        let plan = self.exchange;
        let n = plan.basis.nao();
        let points: &[[f64; 3]] = &block.points;
        assert!(std::sync::Arc::ptr_eq(&plan.owner, &block.owner));
        assert_eq!(fields.len(), points.len() * spins * n);
        assert_eq!(actions.len(), fields.len());
        assert_eq!(hosts.len(), points.len());
        assert_eq!(quadrature.len(), points.len());
        assert!((1..=2).contains(&spins));
        if weights[1] != 0. {
            check_erf_omega(omega);
        }
        actions.fill(0.);
        let mut scratch = ForceScratch::default();
        let atoms = self.atoms;
        for (idx, item) in plan.pairs.iter().enumerate() {
            let (i, j) = (item.i, item.j);
            let fresh;
            let pair = if let Some(pair) = self.pairs.get(idx) {
                pair
            } else {
                fresh = plan.force_pair(item);
                &fresh
            };
            let (ni, nj) = (
                plan.basis.shells()[i].n_func(),
                plan.basis.shells()[j].n_func(),
            );
            let symmetry = if i == j { 0.5 } else { 1. };
            for (group, chunk) in points.chunks(4).enumerate() {
                let start = 4 * group;
                let lanes = chunk.len();
                pair.evaluate(
                    std::array::from_fn(|k| chunk[k.min(lanes - 1)]),
                    weights,
                    omega,
                    &mut scratch,
                );
                let centers = [atoms[i], atoms[j]];
                let active = centers
                    .map(|atom| hosts[start..start + lanes].iter().any(|&h| h != Some(atom)));
                let mut partial = [[[0.; 4]; 3]; 2];
                for mu in 0..ni {
                    let p = plan.offsets[i] + mu;
                    for nu in 0..nj {
                        let q = plan.offsets[j] + nu;
                        let c = mu * nj + nu;
                        let v = pair.value(c, &scratch);
                        let mut density = [0.; 4];
                        for k in 0..lanes {
                            for spin in 0..spins {
                                let base = ((start + k) * spins + spin) * n;
                                let (fp, fq) = (fields[base + p], fields[base + q]);
                                actions[base + p] += v[k] * fq;
                                if i != j {
                                    actions[base + q] += v[k] * fp;
                                }
                                density[k] += fp * fq;
                            }
                        }
                        for side in 0..2 {
                            if active[side] {
                                for axis in 0..3 {
                                    let deriv = pair.derivative(side, axis, c, &scratch);
                                    for k in 0..4 {
                                        partial[side][axis][k] += density[k] * deriv[k];
                                    }
                                }
                            }
                        }
                    }
                }
                for (side, atom) in centers.into_iter().enumerate() {
                    for k in 0..lanes {
                        let host = hosts[start + k];
                        if host == Some(atom) {
                            continue;
                        }
                        let factor = symmetry * scale * quadrature[start + k];
                        for axis in 0..3 {
                            let value = factor * partial[side][axis][k];
                            gradient[atom][axis] += value;
                            if let Some(host) = host {
                                gradient[host][axis] -= value;
                            }
                        }
                    }
                }
            }
        }
    }
}
