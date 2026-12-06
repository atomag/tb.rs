//! Per-site normalized Gaussian surface integrals and analytic nuclear derivatives for PCM.
//!
//! Each continuum-solvation surface site `g` carries its own center `s_g`, Gaussian
//! exponent `xi_g` (`erf(xi_g |r - s_g|) / |r - s_g|`), and owning atom `owners[g]`.
//! Canonical AO pairs use the lower-triangular packing `mu * (mu + 1) / 2 + nu` (`mu >= nu`).

use super::{exchange_pair, pair_data};
use crate::cd::{pair_count, pair_index};
use crate::engine::deriv::{accumulate_center_derivative, AxisDeriv};
use crate::engine::os::grid_force::{ForcePair, ForceScratch};
use crate::engine::os::{GridCoulombPair, GridCoulombScratch};
use crate::integrals::{check_erf_omega, effective_coeffs, to_func_1e};
use crate::math::am::n_cart;
use crate::shell::{Basis, Shell};
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
use rayon::prelude::*;

struct PreparedPair {
    si: usize,
    sj: usize,
    off_i: usize,
    off_j: usize,
    nf_i: usize,
    nf_j: usize,
    primitives: Vec<(f64, f64, f64)>,
}

fn surviving_pairs(basis: &Basis) -> Vec<PreparedPair> {
    let shells = basis.shells();
    let offs = basis.offsets();
    let eff: Vec<Vec<f64>> = shells.iter().map(effective_coeffs).collect();
    let mut pairs = Vec::new();
    for (si, sa) in shells.iter().enumerate() {
        for (sj, sb) in shells.iter().enumerate().take(si + 1) {
            let data = pair_data(sa, sb, &eff[si], &eff[sj]);
            if !data.primitives.is_empty() {
                pairs.push(PreparedPair {
                    si,
                    sj,
                    off_i: offs[si],
                    off_j: offs[sj],
                    nf_i: sa.n_func(),
                    nf_j: sb.n_func(),
                    primitives: data.primitives,
                });
            }
        }
    }
    pairs
}

fn prepared_erf_pairs(basis: &Basis) -> Vec<(PreparedPair, GridCoulombPair)> {
    let shells = basis.shells();
    surviving_pairs(basis)
        .into_iter()
        .map(|p| {
            let gp = exchange_pair(&shells[p.si], &shells[p.sj], &p.primitives);
            (p, gp)
        })
        .collect()
}

fn check_centers(centers: &[[f64; 3]]) {
    for c in centers {
        assert!(
            c.iter().all(|v| v.is_finite()),
            "surface site center must be finite"
        );
    }
}

fn check_sites(centers: &[[f64; 3]], exponents: &[f64]) {
    assert_eq!(
        centers.len(),
        exponents.len(),
        "Gaussian surface centers and exponents must have identical length"
    );
    check_centers(centers);
    for &xi in exponents {
        check_erf_omega(xi);
    }
}

fn check_optional_sites(centers: &[[f64; 3]], exponents: Option<&[f64]>) {
    match exponents {
        Some(exps) => check_sites(centers, exps),
        None => check_centers(centers),
    }
}

enum SecondShift {
    Value(GridCoulombPair),
    Center(AxisDeriv, Box<SecondShift>, Option<Box<SecondShift>>),
}

impl SecondShift {
    fn new(
        shells: [&Shell; 2],
        angular: [usize; 2],
        primitives: &[(f64, f64, f64)],
        axes: &[(usize, usize)],
    ) -> Self {
        let Some((&(side, axis), rest)) = axes.split_first() else {
            return Self::Value(GridCoulombPair::new(
                angular[0],
                angular[1],
                shells[0].center(),
                shells[1].center(),
                primitives,
            ));
        };
        let weighted: Vec<_> = primitives
            .iter()
            .map(|&(a, b, c)| (a, b, c * 2.0 * if side == 0 { a } else { b }))
            .collect();
        let mut raised = angular;
        raised[side] += 1;
        let high = Box::new(Self::new(shells, raised, &weighted, rest));
        let low = (angular[side] > 0).then(|| {
            let mut lowered = angular;
            lowered[side] -= 1;
            Box::new(Self::new(shells, lowered, primitives, rest))
        });
        Self::Center(
            AxisDeriv {
                l: angular[side],
                cart_axis: axis,
                outer: if side == 1 { n_cart(angular[0]) } else { 1 },
                inner: if side == 0 { n_cart(angular[1]) } else { 1 },
            },
            high,
            low,
        )
    }

    fn evaluate_erf(
        &self,
        point: [f64; 3],
        omega: f64,
        scratch: &mut GridCoulombScratch,
    ) -> Vec<f64> {
        match self {
            Self::Value(pair) => {
                let (a, b) = pair.dims();
                let mut out = vec![0.0; a * b];
                pair.eval_erf_into(point, omega, scratch, &mut out);
                out
            }
            Self::Center(axis, high, low) => {
                let h = high.evaluate_erf(point, omega, scratch);
                let l = low
                    .as_ref()
                    .map(|lower| lower.evaluate_erf(point, omega, scratch));
                let mut out = vec![0.0; axis.outer * n_cart(axis.l) * axis.inner];
                accumulate_center_derivative(*axis, 1.0, &h, l.as_deref(), &mut out);
                out
            }
        }
    }
}

impl Basis {
    /// Fill row-major `[n_sites, npair]` positive Gaussian-charge integrals
    /// `<mu | erf(xi_g |r - s_g|) / |r - s_g| | nu>` (`mu >= nu`).
    pub fn gaussian_surface_packed(
        &self,
        centers: &[[f64; 3]],
        exponents: &[f64],
        out: &mut [f64],
    ) {
        self.surface_packed_impl(centers, Some(exponents), out);
    }

    /// Fill row-major `[n_sites, npair]` positive bare point-Coulomb integrals
    /// `<mu | 1 / |r - s_g| | nu>` (`mu >= nu`), used by ddCOSMO.
    pub fn point_surface_packed(&self, centers: &[[f64; 3]], out: &mut [f64]) {
        self.surface_packed_impl(centers, None, out);
    }

    fn surface_packed_impl(
        &self,
        centers: &[[f64; 3]],
        exponents: Option<&[f64]>,
        out: &mut [f64],
    ) {
        check_optional_sites(centers, exponents);
        let npair = pair_count(self.nao());
        let n_sites = centers.len();
        assert_eq!(
            out.len(),
            n_sites * npair,
            "surface_packed output must have length n_sites * npair"
        );
        if n_sites == 0 || npair == 0 {
            return;
        }
        out.fill(0.0);
        let pairs = prepared_erf_pairs(self);

        let fill_chunk = |site_start: usize, chunk_out: &mut [f64]| {
            let chunk_sites = chunk_out.len() / npair;
            let mut ladder = Vec::new();
            let mut theta = Vec::new();
            let mut values = Vec::new();
            for (meta, gp) in &pairs {
                for local_base in (0..chunk_sites).step_by(4) {
                    let lanes = (chunk_sites - local_base).min(4);
                    let pts = std::array::from_fn(|k| {
                        centers[site_start + local_base + k.min(lanes - 1)]
                    });
                    if let Some(exps) = exponents {
                        let xis = std::array::from_fn(|k| {
                            exps[site_start + local_base + k.min(lanes - 1)]
                        });
                        gp.eval_four_erf(pts, xis, &mut ladder, &mut theta, &mut values);
                    } else {
                        gp.weighted_four(
                            pts,
                            [1.0, 0.0],
                            0.0,
                            &mut ladder,
                            &mut theta,
                            &mut values,
                        );
                    }
                    for mu in 0..meta.nf_i {
                        let p = meta.off_i + mu;
                        let nu_end = if meta.si == meta.sj {
                            mu + 1
                        } else {
                            meta.nf_j
                        };
                        for nu in 0..nu_end {
                            let q = meta.off_j + nu;
                            let pidx = pair_index(p, q);
                            let vals = values[mu * meta.nf_j + nu];
                            for k in 0..lanes {
                                chunk_out[(local_base + k) * npair + pidx] = vals[k];
                            }
                        }
                    }
                }
            }
        };

        const SITE_TILE: usize = 64;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        {
            out.par_chunks_mut(SITE_TILE * npair)
                .enumerate()
                .for_each(|(tile, chunk)| fill_chunk(tile * SITE_TILE, chunk));
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        {
            fill_chunk(0, out);
        }
    }

    /// Streamed matrix-free surface potential `out[g] = sum_{mu >= nu} L_{g, mu nu} * weighted_packed_dm[mu, nu]`.
    ///
    /// `weighted_packed_dm` stores `D_{mu,mu}` on the diagonal and `D_{mu,nu} + D_{nu,mu}` off-diagonal.
    pub fn gaussian_surface_potential(
        &self,
        centers: &[[f64; 3]],
        exponents: &[f64],
        weighted_packed_dm: &[f64],
        out: &mut [f64],
    ) {
        self.surface_potential_impl(centers, Some(exponents), weighted_packed_dm, out);
    }

    /// Streamed matrix-free point-Coulomb surface potential `out[g] = sum_{mu >= nu} <mu|1/|r-s_g||nu> * d_{mu,nu}`.
    pub fn point_surface_potential(
        &self,
        centers: &[[f64; 3]],
        weighted_packed_dm: &[f64],
        out: &mut [f64],
    ) {
        self.surface_potential_impl(centers, None, weighted_packed_dm, out);
    }

    fn surface_potential_impl(
        &self,
        centers: &[[f64; 3]],
        exponents: Option<&[f64]>,
        weighted_packed_dm: &[f64],
        out: &mut [f64],
    ) {
        check_optional_sites(centers, exponents);
        let npair = pair_count(self.nao());
        assert_eq!(weighted_packed_dm.len(), npair);
        assert_eq!(out.len(), centers.len());
        out.fill(0.0);
        if centers.is_empty() || npair == 0 {
            return;
        }
        let pairs = prepared_erf_pairs(self);

        let eval_chunk = |site_start: usize, chunk_out: &mut [f64]| {
            let chunk_sites = chunk_out.len();
            let mut ladder = Vec::new();
            let mut theta = Vec::new();
            let mut values = Vec::new();
            for (meta, gp) in &pairs {
                for local_base in (0..chunk_sites).step_by(4) {
                    let lanes = (chunk_sites - local_base).min(4);
                    let pts = std::array::from_fn(|k| {
                        centers[site_start + local_base + k.min(lanes - 1)]
                    });
                    if let Some(exps) = exponents {
                        let xis = std::array::from_fn(|k| {
                            exps[site_start + local_base + k.min(lanes - 1)]
                        });
                        gp.eval_four_erf(pts, xis, &mut ladder, &mut theta, &mut values);
                    } else {
                        gp.weighted_four(
                            pts,
                            [1.0, 0.0],
                            0.0,
                            &mut ladder,
                            &mut theta,
                            &mut values,
                        );
                    }
                    let mut acc = [0.0; 4];
                    for mu in 0..meta.nf_i {
                        let p = meta.off_i + mu;
                        let nu_end = if meta.si == meta.sj {
                            mu + 1
                        } else {
                            meta.nf_j
                        };
                        for nu in 0..nu_end {
                            let q = meta.off_j + nu;
                            let dm_val = weighted_packed_dm[pair_index(p, q)];
                            let vals = values[mu * meta.nf_j + nu];
                            for k in 0..lanes {
                                acc[k] += dm_val * vals[k];
                            }
                        }
                    }
                    for k in 0..lanes {
                        chunk_out[local_base + k] += acc[k];
                    }
                }
            }
        };

        const SITE_TILE: usize = 128;
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        {
            out.par_chunks_mut(SITE_TILE)
                .enumerate()
                .for_each(|(tile, chunk)| eval_chunk(tile * SITE_TILE, chunk));
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        {
            eval_chunk(0, out);
        }
    }

    /// Streamed matrix-free packed AO operator `out_packed[mu, nu] = sum_g L_{g, mu nu} * weights[g]`.
    pub fn gaussian_surface_fock(
        &self,
        centers: &[[f64; 3]],
        exponents: &[f64],
        weights: &[f64],
        out_packed: &mut [f64],
    ) {
        self.surface_fock_impl(centers, Some(exponents), weights, out_packed);
    }

    /// Streamed matrix-free point-Coulomb packed AO operator `out_packed[mu, nu] = sum_g <mu|1/|r-s_g||nu> * weights[g]`.
    pub fn point_surface_fock(
        &self,
        centers: &[[f64; 3]],
        weights: &[f64],
        out_packed: &mut [f64],
    ) {
        self.surface_fock_impl(centers, None, weights, out_packed);
    }

    fn surface_fock_impl(
        &self,
        centers: &[[f64; 3]],
        exponents: Option<&[f64]>,
        weights: &[f64],
        out_packed: &mut [f64],
    ) {
        check_optional_sites(centers, exponents);
        let npair = pair_count(self.nao());
        assert_eq!(weights.len(), centers.len());
        assert_eq!(out_packed.len(), npair);
        out_packed.fill(0.0);
        if centers.is_empty() || npair == 0 {
            return;
        }
        let shells = self.shells();
        let pairs = surviving_pairs(self);
        let eval_pair = |meta: &PreparedPair| -> Vec<(usize, f64)> {
            let gp = exchange_pair(&shells[meta.si], &shells[meta.sj], &meta.primitives);
            let mut ladder = Vec::new();
            let mut theta = Vec::new();
            let mut values = Vec::new();
            let mut block_sum = vec![0.0; meta.nf_i * meta.nf_j];
            for base in (0..centers.len()).step_by(4) {
                let lanes = (centers.len() - base).min(4);
                let w = [
                    weights[base],
                    if lanes > 1 { weights[base + 1] } else { 0.0 },
                    if lanes > 2 { weights[base + 2] } else { 0.0 },
                    if lanes > 3 { weights[base + 3] } else { 0.0 },
                ];
                if w == [0.0; 4] {
                    continue;
                }
                let pts = std::array::from_fn(|k| centers[base + k.min(lanes - 1)]);
                if let Some(exps) = exponents {
                    let xis = std::array::from_fn(|k| exps[base + k.min(lanes - 1)]);
                    gp.eval_four_erf(pts, xis, &mut ladder, &mut theta, &mut values);
                } else {
                    gp.weighted_four(pts, [1.0, 0.0], 0.0, &mut ladder, &mut theta, &mut values);
                }
                for (slot, vals) in block_sum.iter_mut().zip(&values) {
                    *slot += w[0] * vals[0] + w[1] * vals[1] + w[2] * vals[2] + w[3] * vals[3];
                }
            }
            let mut entries = Vec::with_capacity(meta.nf_i * meta.nf_j);
            for mu in 0..meta.nf_i {
                let p = meta.off_i + mu;
                let nu_end = if meta.si == meta.sj {
                    mu + 1
                } else {
                    meta.nf_j
                };
                for nu in 0..nu_end {
                    let q = meta.off_j + nu;
                    entries.push((pair_index(p, q), block_sum[mu * meta.nf_j + nu]));
                }
            }
            entries
        };

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let blocks: Vec<Vec<(usize, f64)>> = pairs.par_iter().map(eval_pair).collect();
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let blocks: Vec<Vec<(usize, f64)>> = pairs.iter().map(eval_pair).collect();

        for entries in blocks {
            for (pidx, val) in entries {
                out_packed[pidx] = val;
            }
        }
    }

    /// Accumulate `gradient[A] += sum_g weights[g] * sum_{mu >= nu} d_{mu,nu} * d(L_{g, mu nu})/dR_A`.
    ///
    /// Pass `weights = -q_rxn` to accumulate `-q_rxn^T d(L d)/dR` for PCM nuclear gradients.
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_surface_force(
        &self,
        shell_atoms: &[usize],
        centers: &[[f64; 3]],
        exponents: &[f64],
        owners: &[usize],
        weights: &[f64],
        weighted_packed_dm: &[f64],
        gradient: &mut [[f64; 3]],
    ) {
        self.surface_force_impl(
            shell_atoms,
            centers,
            Some(exponents),
            owners,
            weights,
            weighted_packed_dm,
            gradient,
        );
    }

    /// Accumulate `gradient[A] += sum_g weights[g] * sum_{mu >= nu} d_{mu,nu} * d(<mu|1/|r-s_g||nu>)/dR_A`.
    ///
    /// Pass `weights = +zeta` to accumulate `+zeta^T d(V_e)/dR` for ddCOSMO nuclear gradients.
    #[allow(clippy::too_many_arguments)]
    pub fn point_surface_force(
        &self,
        shell_atoms: &[usize],
        centers: &[[f64; 3]],
        owners: &[usize],
        weights: &[f64],
        weighted_packed_dm: &[f64],
        gradient: &mut [[f64; 3]],
    ) {
        self.surface_force_impl(
            shell_atoms,
            centers,
            None,
            owners,
            weights,
            weighted_packed_dm,
            gradient,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn surface_force_impl(
        &self,
        shell_atoms: &[usize],
        centers: &[[f64; 3]],
        exponents: Option<&[f64]>,
        owners: &[usize],
        weights: &[f64],
        weighted_packed_dm: &[f64],
        gradient: &mut [[f64; 3]],
    ) {
        check_optional_sites(centers, exponents);
        let shells = self.shells();
        assert_eq!(shell_atoms.len(), shells.len());
        assert_eq!(owners.len(), centers.len());
        assert_eq!(weights.len(), centers.len());
        assert_eq!(weighted_packed_dm.len(), pair_count(self.nao()));
        let n_atoms = gradient.len();
        assert!(owners.iter().all(|&o| o < n_atoms));
        assert!(shell_atoms.iter().all(|&a| a < n_atoms));
        if centers.is_empty() || shells.is_empty() {
            return;
        }

        let pairs = surviving_pairs(self);
        let eval_pair = |meta: &PreparedPair| -> Vec<[f64; 3]> {
            let mut local_grad = vec![[0.0; 3]; n_atoms];
            let pair_atoms = [shell_atoms[meta.si], shell_atoms[meta.sj]];
            if meta.si == meta.sj && owners.iter().all(|&o| o == pair_atoms[0]) {
                return local_grad;
            }
            let fp = ForcePair::new([&shells[meta.si], &shells[meta.sj]], &meta.primitives);
            let mut scratch = ForceScratch::default();
            for base in (0..centers.len()).step_by(4) {
                let lanes = (centers.len() - base).min(4);
                let w = [
                    weights[base],
                    if lanes > 1 { weights[base + 1] } else { 0.0 },
                    if lanes > 2 { weights[base + 2] } else { 0.0 },
                    if lanes > 3 { weights[base + 3] } else { 0.0 },
                ];
                if w == [0.0; 4] {
                    continue;
                }
                let active =
                    pair_atoms.map(|atom| owners[base..base + lanes].iter().any(|&o| o != atom));
                if !active[0] && !active[1] {
                    continue;
                }
                let pts = std::array::from_fn(|k| centers[base + k.min(lanes - 1)]);
                if let Some(exps) = exponents {
                    let xis = std::array::from_fn(|k| exps[base + k.min(lanes - 1)]);
                    fp.evaluate_erf(pts, xis, &mut scratch);
                } else {
                    fp.evaluate(pts, [1.0, 0.0], 0.0, &mut scratch);
                }
                let mut partial = [[[0.0; 4]; 3]; 2];
                for mu in 0..meta.nf_i {
                    let p = meta.off_i + mu;
                    let nu_end = if meta.si == meta.sj {
                        mu + 1
                    } else {
                        meta.nf_j
                    };
                    for nu in 0..nu_end {
                        let q = meta.off_j + nu;
                        let dm_val = weighted_packed_dm[pair_index(p, q)];
                        if dm_val == 0.0 {
                            continue;
                        }
                        let c = mu * meta.nf_j + nu;
                        for side in 0..2 {
                            if active[side] {
                                for axis in 0..3 {
                                    let deriv = fp.derivative(side, axis, c, &scratch);
                                    for k in 0..lanes {
                                        partial[side][axis][k] += dm_val * deriv[k];
                                    }
                                }
                            }
                        }
                    }
                }
                for (side, atom) in pair_atoms.into_iter().enumerate() {
                    if !active[side] {
                        continue;
                    }
                    for k in 0..lanes {
                        let host = owners[base + k];
                        if host == atom || w[k] == 0.0 {
                            continue;
                        }
                        for axis in 0..3 {
                            let val = w[k] * partial[side][axis][k];
                            local_grad[atom][axis] += val;
                            local_grad[host][axis] -= val;
                        }
                    }
                }
            }
            local_grad
        };

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let partials: Vec<Vec<[f64; 3]>> = pairs.par_iter().map(eval_pair).collect();
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let partials: Vec<Vec<[f64; 3]>> = pairs.iter().map(eval_pair).collect();

        for part in partials {
            for (dst, src) in gradient.iter_mut().zip(part) {
                for axis in 0..3 {
                    dst[axis] += src[axis];
                }
            }
        }
    }

    /// Directional first derivatives along nuclear displacement `direction` (`[n_atoms][3]`):
    /// - `d_potential_out[g] = sum_{mu >= nu} (D_direction L_{g, mu nu}) * weighted_packed_dm[mu, nu]`
    /// - `d_fock_packed_out[mu, nu] = sum_g (D_direction L_{g, mu nu}) * weights[g]`
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_surface_directional_first(
        &self,
        shell_atoms: &[usize],
        centers: &[[f64; 3]],
        exponents: &[f64],
        owners: &[usize],
        direction: &[[f64; 3]],
        weighted_packed_dm: &[f64],
        weights: &[f64],
        d_potential_out: &mut [f64],
        d_fock_packed_out: &mut [f64],
    ) {
        check_sites(centers, exponents);
        let shells = self.shells();
        let npair = pair_count(self.nao());
        let n_sites = centers.len();
        let n_atoms = direction.len();
        assert_eq!(shell_atoms.len(), shells.len());
        assert_eq!(owners.len(), n_sites);
        assert_eq!(weights.len(), n_sites);
        assert_eq!(weighted_packed_dm.len(), npair);
        assert_eq!(d_potential_out.len(), n_sites);
        assert_eq!(d_fock_packed_out.len(), npair);
        assert!(owners.iter().all(|&o| o < n_atoms));
        assert!(shell_atoms.iter().all(|&a| a < n_atoms));
        d_potential_out.fill(0.0);
        d_fock_packed_out.fill(0.0);
        if n_sites == 0 || npair == 0 {
            return;
        }

        for meta in surviving_pairs(self) {
            let pair_atoms = [shell_atoms[meta.si], shell_atoms[meta.sj]];
            let fp = ForcePair::new([&shells[meta.si], &shells[meta.sj]], &meta.primitives);
            let mut scratch = ForceScratch::default();
            for base in (0..n_sites).step_by(4) {
                let lanes = (n_sites - base).min(4);
                let rel: [[[f64; 4]; 3]; 2] = std::array::from_fn(|side| {
                    let atom = pair_atoms[side];
                    std::array::from_fn(|axis| {
                        std::array::from_fn(|k| {
                            if k < lanes {
                                let host = owners[base + k];
                                direction[atom][axis] - direction[host][axis]
                            } else {
                                0.0
                            }
                        })
                    })
                });
                let active = [0, 1].map(|side| {
                    (0..3).any(|axis| rel[side][axis][..lanes].iter().any(|&v| v != 0.0))
                });
                if !active[0] && !active[1] {
                    continue;
                }
                let pts = std::array::from_fn(|k| centers[base + k.min(lanes - 1)]);
                let xis = std::array::from_fn(|k| exponents[base + k.min(lanes - 1)]);
                fp.evaluate_erf(pts, xis, &mut scratch);
                let w = [
                    weights[base],
                    if lanes > 1 { weights[base + 1] } else { 0.0 },
                    if lanes > 2 { weights[base + 2] } else { 0.0 },
                    if lanes > 3 { weights[base + 3] } else { 0.0 },
                ];
                for mu in 0..meta.nf_i {
                    let p = meta.off_i + mu;
                    let nu_end = if meta.si == meta.sj {
                        mu + 1
                    } else {
                        meta.nf_j
                    };
                    for nu in 0..nu_end {
                        let q = meta.off_j + nu;
                        let pidx = pair_index(p, q);
                        let dm_val = weighted_packed_dm[pidx];
                        let c = mu * meta.nf_j + nu;
                        let mut dl = [0.0; 4];
                        for side in 0..2 {
                            if active[side] {
                                for axis in 0..3 {
                                    let deriv = fp.derivative(side, axis, c, &scratch);
                                    for k in 0..lanes {
                                        dl[k] += rel[side][axis][k] * deriv[k];
                                    }
                                }
                            }
                        }
                        let mut fock_acc = 0.0;
                        for k in 0..lanes {
                            d_potential_out[base + k] += dm_val * dl[k];
                            fock_acc += w[k] * dl[k];
                        }
                        d_fock_packed_out[pidx] += fock_acc;
                    }
                }
            }
        }
    }

    /// Single-pass Cartesian first derivatives for all `3 * n_atoms` nuclear coordinates:
    /// - `d_potentials_out` (`[3 * n_atoms, n_sites]` row-major): `(dL/dR_coord * d)[g]`
    /// - `d_focks_packed_out` (`[3 * n_atoms, npair]` row-major): `((dL/dR_coord)^T * weights)[mu, nu]`
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_surface_all_first(
        &self,
        shell_atoms: &[usize],
        n_atoms: usize,
        centers: &[[f64; 3]],
        exponents: &[f64],
        owners: &[usize],
        weighted_packed_dm: &[f64],
        weights: &[f64],
        d_potentials_out: &mut [f64],
        d_focks_packed_out: &mut [f64],
    ) {
        check_sites(centers, exponents);
        let shells = self.shells();
        let npair = pair_count(self.nao());
        let n_sites = centers.len();
        let nc = 3 * n_atoms;
        let want_focks = !d_focks_packed_out.is_empty();
        assert_eq!(shell_atoms.len(), shells.len());
        assert_eq!(owners.len(), n_sites);
        assert_eq!(weighted_packed_dm.len(), npair);
        assert_eq!(d_potentials_out.len(), nc * n_sites);
        if want_focks {
            assert_eq!(weights.len(), n_sites);
            assert_eq!(d_focks_packed_out.len(), nc * npair);
        } else {
            assert!(weights.is_empty());
        }
        assert!(owners.iter().all(|&o| o < n_atoms));
        assert!(shell_atoms.iter().all(|&a| a < n_atoms));
        d_potentials_out.fill(0.0);
        if want_focks {
            d_focks_packed_out.fill(0.0);
        }
        if n_sites == 0 || npair == 0 || nc == 0 {
            return;
        }

        for meta in surviving_pairs(self) {
            let pair_atoms = [shell_atoms[meta.si], shell_atoms[meta.sj]];
            if meta.si == meta.sj && owners.iter().all(|&o| o == pair_atoms[0]) {
                continue;
            }
            let fp = ForcePair::new([&shells[meta.si], &shells[meta.sj]], &meta.primitives);
            let mut scratch = ForceScratch::default();
            for base in (0..n_sites).step_by(4) {
                let lanes = (n_sites - base).min(4);
                let active =
                    pair_atoms.map(|atom| owners[base..base + lanes].iter().any(|&o| o != atom));
                if !active[0] && !active[1] {
                    continue;
                }
                let pts = std::array::from_fn(|k| centers[base + k.min(lanes - 1)]);
                let xis = std::array::from_fn(|k| exponents[base + k.min(lanes - 1)]);
                fp.evaluate_erf(pts, xis, &mut scratch);
                let mut dm_dot = [[[0.0; 4]; 3]; 2];
                for mu in 0..meta.nf_i {
                    let p = meta.off_i + mu;
                    let nu_end = if meta.si == meta.sj {
                        mu + 1
                    } else {
                        meta.nf_j
                    };
                    for nu in 0..nu_end {
                        let q = meta.off_j + nu;
                        let pidx = pair_index(p, q);
                        let dm_val = weighted_packed_dm[pidx];
                        let c = mu * meta.nf_j + nu;
                        for side in 0..2 {
                            if !active[side] {
                                continue;
                            }
                            let atom = pair_atoms[side];
                            for axis in 0..3 {
                                let deriv = fp.derivative(side, axis, c, &scratch);
                                let coord_atom = 3 * atom + axis;
                                for k in 0..lanes {
                                    let host = owners[base + k];
                                    if host == atom {
                                        continue;
                                    }
                                    dm_dot[side][axis][k] += dm_val * deriv[k];
                                    if want_focks {
                                        let w = weights[base + k];
                                        if w != 0.0 {
                                            let wf = w * deriv[k];
                                            d_focks_packed_out[coord_atom * npair + pidx] += wf;
                                            d_focks_packed_out[(3 * host + axis) * npair + pidx] -=
                                                wf;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for side in 0..2 {
                    if !active[side] {
                        continue;
                    }
                    let atom = pair_atoms[side];
                    for axis in 0..3 {
                        let coord_atom = 3 * atom + axis;
                        for k in 0..lanes {
                            let host = owners[base + k];
                            if host == atom {
                                continue;
                            }
                            let val = dm_dot[side][axis][k];
                            d_potentials_out[coord_atom * n_sites + base + k] += val;
                            d_potentials_out[(3 * host + axis) * n_sites + base + k] -= val;
                        }
                    }
                }
            }
        }
    }

    /// Accumulate second nuclear derivatives `sum_g weights[g] * sum_{mu >= nu} d_{mu,nu} * d²L_{g, mu nu}/(dR_p dR_q)`
    /// into row-major `hessian` of shape `(3 * n_atoms, 3 * n_atoms)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_surface_hessian(
        &self,
        shell_atoms: &[usize],
        n_atoms: usize,
        centers: &[[f64; 3]],
        exponents: &[f64],
        owners: &[usize],
        weights: &[f64],
        weighted_packed_dm: &[f64],
        hessian: &mut [f64],
    ) {
        check_sites(centers, exponents);
        let shells = self.shells();
        let nc = 3 * n_atoms;
        let n_sites = centers.len();
        assert_eq!(shell_atoms.len(), shells.len());
        assert_eq!(owners.len(), n_sites);
        assert_eq!(weights.len(), n_sites);
        assert_eq!(weighted_packed_dm.len(), pair_count(self.nao()));
        assert_eq!(hessian.len(), nc * nc);
        assert!(owners.iter().all(|&o| o < n_atoms));
        assert!(shell_atoms.iter().all(|&a| a < n_atoms));
        if n_sites == 0 || shells.is_empty() || nc == 0 {
            return;
        }

        let pairs = surviving_pairs(self);
        let eval_pair = |meta: &PreparedPair| -> Vec<f64> {
            let mut local_h = vec![0.0; nc * nc];
            let pair_atoms = [shell_atoms[meta.si], shell_atoms[meta.sj]];
            let (sa, sb) = (&shells[meta.si], &shells[meta.sj]);
            let mut scratch = GridCoulombScratch::default();
            for k0 in 0..6 {
                let (s0, a0) = (k0 / 3, k0 % 3);
                let c0 = pair_atoms[s0];
                for k1 in k0..6 {
                    let (s1, a1) = (k1 / 3, k1 % 3);
                    let c1 = pair_atoms[s1];
                    let mut shift = None;
                    for g in 0..n_sites {
                        let host = owners[g];
                        let w = weights[g];
                        if host == c0 || host == c1 || w == 0.0 {
                            continue;
                        }
                        let pair = shift.get_or_insert_with(|| {
                            SecondShift::new(
                                [sa, sb],
                                [sa.l(), sb.l()],
                                &meta.primitives,
                                &[(s0, a0), (s1, a1)],
                            )
                        });
                        let block = to_func_1e(
                            pair.evaluate_erf(centers[g], exponents[g], &mut scratch),
                            sa,
                            sb,
                        );
                        let mut dot = 0.0;
                        for mu in 0..meta.nf_i {
                            let p = meta.off_i + mu;
                            let nu_end = if meta.si == meta.sj {
                                mu + 1
                            } else {
                                meta.nf_j
                            };
                            let row = &block[mu * meta.nf_j..(mu + 1) * meta.nf_j];
                            for nu in 0..nu_end {
                                let q = meta.off_j + nu;
                                dot += weighted_packed_dm[pair_index(p, q)] * row[nu];
                            }
                        }
                        let val = w * dot;
                        let t0 = [(c0, 1.0), (host, -1.0)];
                        let t1 = [(c1, 1.0), (host, -1.0)];
                        for &(at_p, sgn_p) in &t0 {
                            let p_coord = 3 * at_p + a0;
                            for &(at_q, sgn_q) in &t1 {
                                let q_coord = 3 * at_q + a1;
                                let contrib = sgn_p * sgn_q * val;
                                local_h[p_coord * nc + q_coord] += contrib;
                                if k0 != k1 {
                                    local_h[q_coord * nc + p_coord] += contrib;
                                }
                            }
                        }
                    }
                }
            }
            local_h
        };

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let reduced: Vec<f64> = pairs
            .par_iter()
            .fold(
                || vec![0.0; nc * nc],
                |mut acc, meta| {
                    let part = eval_pair(meta);
                    for (d, s) in acc.iter_mut().zip(part) {
                        *d += s;
                    }
                    acc
                },
            )
            .reduce(
                || vec![0.0; nc * nc],
                |mut a, b| {
                    for (d, s) in a.iter_mut().zip(b) {
                        *d += s;
                    }
                    a
                },
            );
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let reduced: Vec<f64> = {
            let mut acc = vec![0.0; nc * nc];
            for meta in &pairs {
                let part = eval_pair(meta);
                for (d, s) in acc.iter_mut().zip(part) {
                    *d += s;
                }
            }
            acc
        };

        for (dst, src) in hessian.iter_mut().zip(reduced) {
            *dst += src;
        }
    }

    /// Accumulate directional second-derivative action
    /// `out[A][axis] += sum_g weights[g] * sum_{mu >= nu} d_{mu,nu} * d/dR_{A,axis} (D_direction L_{g, mu nu})`
    /// in a single shell-pair pass without allocating a `(3N, 3N)` Hessian.
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_surface_second_action(
        &self,
        shell_atoms: &[usize],
        centers: &[[f64; 3]],
        exponents: &[f64],
        owners: &[usize],
        direction: &[[f64; 3]],
        weights: &[f64],
        weighted_packed_dm: &[f64],
        out: &mut [[f64; 3]],
    ) {
        check_sites(centers, exponents);
        let shells = self.shells();
        let n_atoms = direction.len();
        let n_sites = centers.len();
        assert_eq!(out.len(), n_atoms);
        assert_eq!(shell_atoms.len(), shells.len());
        assert_eq!(owners.len(), n_sites);
        assert_eq!(weights.len(), n_sites);
        assert_eq!(weighted_packed_dm.len(), pair_count(self.nao()));
        assert!(owners.iter().all(|&o| o < n_atoms));
        assert!(shell_atoms.iter().all(|&a| a < n_atoms));
        if n_sites == 0 || shells.is_empty() || n_atoms == 0 {
            return;
        }

        let pairs = surviving_pairs(self);
        let eval_pair = |meta: &PreparedPair| -> Vec<[f64; 3]> {
            let mut local = vec![[0.0; 3]; n_atoms];
            let pair_atoms = [shell_atoms[meta.si], shell_atoms[meta.sj]];
            let (sa, sb) = (&shells[meta.si], &shells[meta.sj]);
            let mut scratch = GridCoulombScratch::default();
            for k0 in 0..6 {
                let (s0, a0) = (k0 / 3, k0 % 3);
                let c0 = pair_atoms[s0];
                for k1 in k0..6 {
                    let (s1, a1) = (k1 / 3, k1 % 3);
                    let c1 = pair_atoms[s1];
                    let mut shift = None;
                    for g in 0..n_sites {
                        let host = owners[g];
                        let w = weights[g];
                        if host == c0 || host == c1 || w == 0.0 {
                            continue;
                        }
                        let d0 = direction[c0][a0] - direction[host][a0];
                        let d1 = direction[c1][a1] - direction[host][a1];
                        if d0 == 0.0 && d1 == 0.0 {
                            continue;
                        }
                        let pair = shift.get_or_insert_with(|| {
                            SecondShift::new(
                                [sa, sb],
                                [sa.l(), sb.l()],
                                &meta.primitives,
                                &[(s0, a0), (s1, a1)],
                            )
                        });
                        let block = to_func_1e(
                            pair.evaluate_erf(centers[g], exponents[g], &mut scratch),
                            sa,
                            sb,
                        );
                        let mut dot = 0.0;
                        for mu in 0..meta.nf_i {
                            let p = meta.off_i + mu;
                            let nu_end = if meta.si == meta.sj {
                                mu + 1
                            } else {
                                meta.nf_j
                            };
                            let row = &block[mu * meta.nf_j..(mu + 1) * meta.nf_j];
                            for nu in 0..nu_end {
                                let q = meta.off_j + nu;
                                dot += weighted_packed_dm[pair_index(p, q)] * row[nu];
                            }
                        }
                        let val = w * dot;
                        if d1 != 0.0 {
                            let v0 = val * d1;
                            local[c0][a0] += v0;
                            local[host][a0] -= v0;
                        }
                        if k0 != k1 && d0 != 0.0 {
                            let v1 = val * d0;
                            local[c1][a1] += v1;
                            local[host][a1] -= v1;
                        }
                    }
                }
            }
            local
        };

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        let reduced: Vec<[f64; 3]> = pairs
            .par_iter()
            .fold(
                || vec![[0.0; 3]; n_atoms],
                |mut acc, meta| {
                    let part = eval_pair(meta);
                    for (dst, src) in acc.iter_mut().zip(part) {
                        for ax in 0..3 {
                            dst[ax] += src[ax];
                        }
                    }
                    acc
                },
            )
            .reduce(
                || vec![[0.0; 3]; n_atoms],
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b) {
                        for ax in 0..3 {
                            dst[ax] += src[ax];
                        }
                    }
                    a
                },
            );
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        let reduced: Vec<[f64; 3]> = {
            let mut acc = vec![[0.0; 3]; n_atoms];
            for meta in &pairs {
                let part = eval_pair(meta);
                for (dst, src) in acc.iter_mut().zip(part) {
                    for ax in 0..3 {
                        dst[ax] += src[ax];
                    }
                }
            }
            acc
        };

        for (dst, src) in out.iter_mut().zip(reduced) {
            for ax in 0..3 {
                dst[ax] += src[ax];
            }
        }
    }

    /// Mixed directional second derivative `sum_g weights[g] * sum_{mu >= nu} d_{mu,nu} * D_a D_b L_{g, mu nu}`
    /// without allocating a `(3N, 3N)` Hessian matrix.
    #[allow(clippy::too_many_arguments)]
    pub fn gaussian_surface_directional_second(
        &self,
        shell_atoms: &[usize],
        centers: &[[f64; 3]],
        exponents: &[f64],
        owners: &[usize],
        dir_a: &[[f64; 3]],
        dir_b: &[[f64; 3]],
        weights: &[f64],
        weighted_packed_dm: &[f64],
    ) -> f64 {
        check_sites(centers, exponents);
        let shells = self.shells();
        let n_atoms = dir_a.len();
        let n_sites = centers.len();
        assert_eq!(dir_b.len(), n_atoms);
        assert_eq!(shell_atoms.len(), shells.len());
        assert_eq!(owners.len(), n_sites);
        assert_eq!(weights.len(), n_sites);
        assert_eq!(weighted_packed_dm.len(), pair_count(self.nao()));
        assert!(owners.iter().all(|&o| o < n_atoms));
        assert!(shell_atoms.iter().all(|&a| a < n_atoms));
        if n_sites == 0 || shells.is_empty() || n_atoms == 0 {
            return 0.0;
        }

        let pairs = surviving_pairs(self);
        let eval_pair = |meta: &PreparedPair| -> f64 {
            let mut sum = 0.0;
            let pair_atoms = [shell_atoms[meta.si], shell_atoms[meta.sj]];
            let (sa, sb) = (&shells[meta.si], &shells[meta.sj]);
            let mut scratch = GridCoulombScratch::default();
            for k0 in 0..6 {
                let (s0, a0) = (k0 / 3, k0 % 3);
                let c0 = pair_atoms[s0];
                for k1 in k0..6 {
                    let (s1, a1) = (k1 / 3, k1 % 3);
                    let c1 = pair_atoms[s1];
                    let mut shift = None;
                    for g in 0..n_sites {
                        let host = owners[g];
                        let w = weights[g];
                        if host == c0 || host == c1 || w == 0.0 {
                            continue;
                        }
                        let da0 = dir_a[c0][a0] - dir_a[host][a0];
                        let db1 = dir_b[c1][a1] - dir_b[host][a1];
                        let coeff = if k0 == k1 {
                            da0 * db1
                        } else {
                            let da1 = dir_a[c1][a1] - dir_a[host][a1];
                            let db0 = dir_b[c0][a0] - dir_b[host][a0];
                            da0 * db1 + da1 * db0
                        };
                        if coeff == 0.0 {
                            continue;
                        }
                        let pair = shift.get_or_insert_with(|| {
                            SecondShift::new(
                                [sa, sb],
                                [sa.l(), sb.l()],
                                &meta.primitives,
                                &[(s0, a0), (s1, a1)],
                            )
                        });
                        let block = to_func_1e(
                            pair.evaluate_erf(centers[g], exponents[g], &mut scratch),
                            sa,
                            sb,
                        );
                        let mut dot = 0.0;
                        for mu in 0..meta.nf_i {
                            let p = meta.off_i + mu;
                            let nu_end = if meta.si == meta.sj {
                                mu + 1
                            } else {
                                meta.nf_j
                            };
                            let row = &block[mu * meta.nf_j..(mu + 1) * meta.nf_j];
                            for nu in 0..nu_end {
                                let q = meta.off_j + nu;
                                dot += weighted_packed_dm[pair_index(p, q)] * row[nu];
                            }
                        }
                        sum += w * coeff * dot;
                    }
                }
            }
            sum
        };

        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm-threads"))]
        {
            pairs.par_iter().map(eval_pair).sum()
        }
        #[cfg(not(any(not(target_arch = "wasm32"), feature = "wasm-threads")))]
        {
            pairs.iter().map(eval_pair).sum()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EriKernel, Shell};

    fn test_basis(centers: &[[f64; 3]]) -> (Basis, Vec<usize>) {
        let shells = vec![
            Shell::new_spherical(0, centers[0], vec![3.4, 0.62], vec![0.45, 0.65]).unwrap(),
            Shell::new_spherical(1, centers[0], vec![1.2, 0.35], vec![0.55, 0.60]).unwrap(),
            Shell::new_spherical(2, centers[0], vec![0.85], vec![1.0]).unwrap(),
            Shell::new_spherical(0, centers[1], vec![2.1, 0.41], vec![0.50, 0.62]).unwrap(),
            Shell::new_spherical(1, centers[1], vec![0.75], vec![1.0]).unwrap(),
            Shell::new(2, centers[2], vec![0.92], vec![1.0]).unwrap(),
        ];
        let shell_atoms = vec![0, 0, 0, 1, 1, 2];
        (Basis::new(shells), shell_atoms)
    }

    #[test]
    fn surface_packed_stream_parity() {
        let atoms = [[0.0, 0.0, 0.0], [1.75, -0.2, 0.3], [-0.55, 1.62, -0.15]];
        let (basis, _) = test_basis(&atoms);
        let nao = basis.nao();
        let npair = pair_count(nao);
        let sites = [
            [0.8, -0.4, 1.9],
            [2.4, 0.7, -0.8],
            [-1.3, 2.2, 0.5],
            [0.2, 0.9, -2.1],
            [1.1, 1.4, 1.2],
        ];
        let xis = [1.35, 2.10, 0.85, 3.25, 1.72];
        let mut packed = vec![0.0; sites.len() * npair];
        basis.gaussian_surface_packed(&sites, &xis, &mut packed);

        for (g, (&site, &xi)) in sites.iter().zip(&xis).enumerate() {
            let full = basis.grid_coulomb_kernel(&[site], EriKernel::Erf { omega: xi });
            for mu in 0..nao {
                for nu in 0..=mu {
                    let diff = (packed[g * npair + pair_index(mu, nu)] - full[mu * nao + nu]).abs();
                    assert!(diff < 1e-14, "site {g} ({mu},{nu}) diff={diff:e}");
                }
            }
        }

        let dm: Vec<f64> = (0..npair)
            .map(|i| 0.07 * ((i as f64 * 1.37).sin()) + 0.02)
            .collect();
        let weights: Vec<f64> = (0..sites.len())
            .map(|g| -0.13 * ((g as f64 + 0.5).cos()))
            .collect();

        let mut pot_stream = vec![0.0; sites.len()];
        basis.gaussian_surface_potential(&sites, &xis, &dm, &mut pot_stream);
        for g in 0..sites.len() {
            let pot_ref: f64 = (0..npair).map(|p| packed[g * npair + p] * dm[p]).sum();
            assert!((pot_stream[g] - pot_ref).abs() < 1e-14);
        }

        let mut fock_stream = vec![0.0; npair];
        basis.gaussian_surface_fock(&sites, &xis, &weights, &mut fock_stream);
        for p in 0..npair {
            let fock_ref: f64 = (0..sites.len())
                .map(|g| packed[g * npair + p] * weights[g])
                .sum();
            assert!((fock_stream[p] - fock_ref).abs() < 1e-14);
        }
    }

    #[test]
    fn surface_derivatives_invariance_accuracy() {
        let atoms = [[0.0, 0.0, 0.0], [1.82, -0.15, 0.25], [-0.48, 1.71, -0.12]];
        let offsets = [
            [0.9, -0.5, 1.8],
            [-0.7, 0.8, -1.6],
            [0.6, 1.1, -0.9],
            [-1.1, -0.4, 1.3],
            [0.3, -1.2, 0.7],
        ];
        let owners = [0usize, 0, 1, 2, 1];
        let xis = [1.45, 2.05, 1.15, 2.65, 1.80];
        let build_sites = |pos: &[[f64; 3]; 3]| -> Vec<[f64; 3]> {
            offsets
                .iter()
                .zip(owners)
                .map(|(off, o)| std::array::from_fn(|k| pos[o][k] + off[k]))
                .collect()
        };

        let (basis, shell_atoms) = test_basis(&atoms);
        let npair = pair_count(basis.nao());
        let dm: Vec<f64> = (0..npair)
            .map(|i| 0.05 * ((i as f64 * 0.91).cos()) + 0.01)
            .collect();
        let weights = [-0.21, 0.14, -0.09, 0.18, -0.11];
        let sites = build_sites(&atoms);

        let mut grad = vec![[0.0; 3]; 3];
        basis.gaussian_surface_force(
            &shell_atoms,
            &sites,
            &xis,
            &owners,
            &weights,
            &dm,
            &mut grad,
        );
        for axis in 0..3 {
            let sum: f64 = grad.iter().map(|g| g[axis]).sum();
            assert!(sum.abs() < 1e-14, "force translation sum={sum:e}");
        }

        let nc = 9;
        let mut all_dpot = vec![0.0; nc * sites.len()];
        let mut all_dfock = vec![0.0; nc * npair];
        basis.gaussian_surface_all_first(
            &shell_atoms,
            3,
            &sites,
            &xis,
            &owners,
            &dm,
            &weights,
            &mut all_dpot,
            &mut all_dfock,
        );

        let dir_a = [[0.3, -0.2, 0.5], [-0.4, 0.6, -0.1], [0.1, -0.4, -0.4]];
        let dir_b = [[-0.2, 0.5, 0.1], [0.3, -0.1, -0.4], [-0.1, -0.4, 0.3]];
        let mut dir_dpot = vec![0.0; sites.len()];
        let mut dir_dfock = vec![0.0; npair];
        basis.gaussian_surface_directional_first(
            &shell_atoms,
            &sites,
            &xis,
            &owners,
            &dir_a,
            &dm,
            &weights,
            &mut dir_dpot,
            &mut dir_dfock,
        );
        for g in 0..sites.len() {
            let expected: f64 = (0..nc)
                .map(|c| dir_a[c / 3][c % 3] * all_dpot[c * sites.len() + g])
                .sum();
            assert!((dir_dpot[g] - expected).abs() < 1e-14);
        }
        for p in 0..npair {
            let expected: f64 = (0..nc)
                .map(|c| dir_a[c / 3][c % 3] * all_dfock[c * npair + p])
                .sum();
            assert!((dir_dfock[p] - expected).abs() < 1e-14);
        }

        let mut hess = vec![0.0; nc * nc];
        basis.gaussian_surface_hessian(
            &shell_atoms,
            3,
            &sites,
            &xis,
            &owners,
            &weights,
            &dm,
            &mut hess,
        );
        for r in 0..nc {
            for c in 0..nc {
                assert!((hess[r * nc + c] - hess[c * nc + r]).abs() < 1e-14);
            }
            for axis in 0..3 {
                let row_sum: f64 = (0..3).map(|a| hess[r * nc + 3 * a + axis]).sum();
                assert!(row_sum.abs() < 1e-13, "hessian translation={row_sum:e}");
            }
        }

        let d2_ab = basis.gaussian_surface_directional_second(
            &shell_atoms,
            &sites,
            &xis,
            &owners,
            &dir_a,
            &dir_b,
            &weights,
            &dm,
        );
        let mut expected_ab = 0.0;
        for p in 0..nc {
            for q in 0..nc {
                expected_ab += dir_a[p / 3][p % 3] * hess[p * nc + q] * dir_b[q / 3][q % 3];
            }
        }
        assert!((d2_ab - expected_ab).abs() < 1e-14);

        let mut sec_act = vec![[0.0; 3]; 3];
        basis.gaussian_surface_second_action(
            &shell_atoms,
            &sites,
            &xis,
            &owners,
            &dir_a,
            &weights,
            &dm,
            &mut sec_act,
        );
        for p in 0..nc {
            let exp_row: f64 = (0..nc)
                .map(|q| hess[p * nc + q] * dir_a[q / 3][q % 3])
                .sum();
            assert!((sec_act[p / 3][p % 3] - exp_row).abs() < 1e-14);
        }

        // Verify analytical gradient & Hessian against central-step displaced evaluations in test.
        let step = 1e-5;
        for coord in 0..nc {
            let mut plus = atoms;
            let mut minus = atoms;
            plus[coord / 3][coord % 3] += step;
            minus[coord / 3][coord % 3] -= step;
            let (b_plus, _) = test_basis(&plus);
            let (b_minus, _) = test_basis(&minus);
            let s_plus = build_sites(&plus);
            let s_minus = build_sites(&minus);
            let mut pot_p = vec![0.0; sites.len()];
            let mut pot_m = vec![0.0; sites.len()];
            b_plus.gaussian_surface_potential(&s_plus, &xis, &dm, &mut pot_p);
            b_minus.gaussian_surface_potential(&s_minus, &xis, &dm, &mut pot_m);
            let e_plus: f64 = weights.iter().zip(&pot_p).map(|(w, v)| w * v).sum();
            let e_minus: f64 = weights.iter().zip(&pot_m).map(|(w, v)| w * v).sum();
            let fd_g = (e_plus - e_minus) / (2.0 * step);
            assert!(
                (grad[coord / 3][coord % 3] - fd_g).abs() < 1e-9,
                "coord {coord}: analytic={} fd={}",
                grad[coord / 3][coord % 3],
                fd_g
            );
            for g in 0..sites.len() {
                let fd_p = (pot_p[g] - pot_m[g]) / (2.0 * step);
                assert!((all_dpot[coord * sites.len() + g] - fd_p).abs() < 1e-9);
            }

            let mut g_plus = vec![[0.0; 3]; 3];
            let mut g_minus = vec![[0.0; 3]; 3];
            b_plus.gaussian_surface_force(
                &shell_atoms,
                &s_plus,
                &xis,
                &owners,
                &weights,
                &dm,
                &mut g_plus,
            );
            b_minus.gaussian_surface_force(
                &shell_atoms,
                &s_minus,
                &xis,
                &owners,
                &weights,
                &dm,
                &mut g_minus,
            );
            for other in 0..nc {
                let fd_h =
                    (g_plus[other / 3][other % 3] - g_minus[other / 3][other % 3]) / (2.0 * step);
                assert!(
                    (hess[other * nc + coord] - fd_h).abs() < 1e-8,
                    "hess ({other},{coord}): analytic={} fd={}",
                    hess[other * nc + coord],
                    fd_h
                );
            }
        }
    }
}
