// SPDX-License-Identifier: LGPL-3.0-or-later
//! Molecular specialization of simple-dftd3 v1.2.1 damping/atm.f90,
//! commit 3425201769e7c56e98e3831f9bdb7be71cfaec0d.
//!
//! For one origin translation only distinct i>j>k triplets survive. Geometry
//! and damping powers are computed once per pair. With p=(alp+2)/3,
//! (r0ij*r0ik*r0jk/(rij*rik*rjk))^p = product((r0ab/rab)^p).
//! No cutoff or physical term is changed. Exceptional floating-point products
//! use the original combined power expression to avoid premature over/underflow.
use super::{execution::Execution, model::D3Model, D3Parameters, Result};
use mctc::{env::Real, io::Structure};
use std::ops::Range;

const RS9: Real = 4.0 / 3.0;

pub(super) struct AtmResult {
    pub(super) energies: Vec<Real>,
    pub(super) dedcn: Vec<Real>,
    pub(super) gradient: Vec<[Real; 3]>,
    pub(super) sigma: [[Real; 3]; 3],
}

impl AtmResult {
    fn zero<const G: bool>(n: usize) -> Self {
        Self {
            energies: vec![0.0; n],
            dedcn: vec![0.0; if G { n } else { 0 }],
            gradient: vec![[0.0; 3]; if G { n } else { 0 }],
            sigma: [[0.0; 3]; 3],
        }
    }
    fn add(&mut self, other: &Self) {
        for (a, b) in self.energies.iter_mut().zip(&other.energies) {
            *a += b;
        }
        for (a, b) in self.dedcn.iter_mut().zip(&other.dedcn) {
            *a += b;
        }
        for (a, b) in self.gradient.iter_mut().zip(&other.gradient) {
            for c in 0..3 {
                a[c] += b[c];
            }
        }
        for r in 0..3 {
            for c in 0..3 {
                self.sigma[r][c] += other.sigma[r][c];
            }
        }
    }
}

struct Pairs {
    offsets: Vec<usize>,
    r2: Vec<Real>,
    powers: Vec<Real>,
    safe_powers: bool,
    neighbors: Vec<Vec<usize>>,
    edges: Vec<(usize, usize)>,
    jobs: Vec<Range<usize>>,
}

impl Pairs {
    fn new(mol: &Structure, model: &D3Model, cutoff: Real, exponent: Real) -> Self {
        let n = mol.natoms;
        let offsets: Vec<_> = (0..=n).map(|i| i * i.saturating_sub(1) / 2).collect();
        let mut r2 = vec![0.0; offsets[n]];
        let mut powers = vec![0.0; offsets[n]];
        let mut safe_powers = true;
        let mut neighbors = vec![Vec::new(); n];
        let mut edges = Vec::new();
        for i in 0..n {
            let pi = mol.positions[i];
            let start = offsets[i];
            for (j, pj) in mol.positions[..i].iter().enumerate() {
                let x = pj.x - pi.x;
                let y = pj.y - pi.y;
                let z = pj.z - pi.z;
                let rr = x * x + y * y + z * z;
                if rr > cutoff * cutoff || rr < Real::EPSILON {
                    continue;
                }
                r2[start + j] = rr;
                powers[start + j] = (RS9 * model.vdw_radius(j, i) / rr.sqrt()).powf(exponent / 3.0);
                // Three bounded factors and both intermediate products stay
                // normal and finite. Extreme custom exponents use the source
                // expression, including when inf * 0 would obscure a finite result.
                safe_powers &= (1e-100..=1e100).contains(&powers[start + j]);
                neighbors[i].push(j);
                if !neighbors[j].is_empty() {
                    edges.push((i, j));
                }
            }
        }
        let work: usize = edges.iter().map(|&(_, j)| neighbors[j].len()).sum();
        // Small molecules bypass the pool. Weighted edge ranges avoid assigning
        // the entire expensive end of the triangular loop to the last worker.
        let ntasks = if work < 16_384 { 1 } else { 32 };
        let target = work.div_ceil(ntasks).max(1);
        let mut jobs = Vec::new();
        let mut begin = 0;
        let mut count = 0;
        for (edge, &(_, j)) in edges.iter().enumerate() {
            count += neighbors[j].len();
            if count >= target {
                jobs.push(begin..edge + 1);
                begin = edge + 1;
                count = 0;
            }
        }
        if begin < edges.len() {
            jobs.push(begin..edges.len());
        }
        Self {
            offsets,
            r2,
            powers,
            safe_powers,
            neighbors,
            edges,
            jobs,
        }
    }
}

pub(super) fn evaluate<const G: bool>(
    parameters: D3Parameters,
    mol: &Structure,
    cutoff: Real,
    model: &D3Model,
    c6: &[Real],
    derivatives: &[Real],
    execution: &Execution,
) -> Result<AtmResult> {
    if parameters.s9.abs() < Real::EPSILON || mol.natoms < 3 {
        return Ok(AtmResult::zero::<G>(mol.natoms));
    }
    let pairs = Pairs::new(mol, model, cutoff, parameters.alp + 2.0);
    let parts = execution.map(pairs.jobs.len(), |job| {
        evaluate_range::<G>(
            parameters,
            mol,
            model,
            c6,
            derivatives,
            &pairs,
            pairs.jobs[job].clone(),
        )
    })?;
    let mut parts = parts.into_iter();
    let mut result = parts
        .next()
        .unwrap_or_else(|| AtmResult::zero::<G>(mol.natoms));
    for part in parts {
        result.add(&part);
    }
    Ok(result)
}

fn evaluate_range<const G: bool>(
    parameters: D3Parameters,
    mol: &Structure,
    model: &D3Model,
    c6: &[Real],
    dc6: &[Real],
    pairs: &Pairs,
    range: Range<usize>,
) -> AtmResult {
    let n = mol.natoms;
    let exponent = parameters.alp + 2.0;
    let mut out = AtmResult::zero::<G>(n);
    for &(i, j) in &pairs.edges[range] {
        let ri = &pairs.r2[pairs.offsets[i]..pairs.offsets[i + 1]];
        let rj = &pairs.r2[pairs.offsets[j]..pairs.offsets[j + 1]];
        let pi = &pairs.powers[pairs.offsets[i]..pairs.offsets[i + 1]];
        let pj = &pairs.powers[pairs.offsets[j]..pairs.offsets[j + 1]];
        let ci = &c6[i * n..(i + 1) * n];
        let cj = &c6[j * n..(j + 1) * n];
        let r2ij = ri[j];
        let p_ij = pi[j];
        let c6ij = ci[j];
        let posi = mol.positions[i];
        let posj = mol.positions[j];
        let vij = [posj.x - posi.x, posj.y - posi.y, posj.z - posi.z];
        let mut edge_energy = 0.0;
        let mut gi = [0.0; 3];
        let mut gj = [0.0; 3];
        let mut di = 0.0;
        let mut dj = 0.0;
        for &k in &pairs.neighbors[j] {
            let r2ik = ri[k];
            if r2ik == 0.0 {
                continue;
            }
            let r2jk = rj[k];
            let d2 = r2ij * r2ik * r2jk;
            let d = d2.sqrt();
            let d3 = d2 * d;
            let d5 = d3 * d2;
            let power = if pairs.safe_powers {
                p_ij * pi[k] * pj[k]
            } else {
                let r0 = (RS9 * model.vdw_radius(j, i))
                    * (RS9 * model.vdw_radius(k, i))
                    * (RS9 * model.vdw_radius(k, j));
                (r0 / d).powf(exponent / 3.0)
            };
            let damping = 1.0 / (1.0 + 6.0 * power);
            let angular =
                0.375 * (r2ij + r2jk - r2ik) * (r2ij - r2jk + r2ik) * (-r2ij + r2jk + r2ik) / d5
                    + 1.0 / d3;
            let c6ik = ci[k];
            let c6jk = cj[k];
            let c9 = -parameters.s9 * (c6ij * c6ik * c6jk).abs().sqrt();
            let triple_energy = angular * damping * c9;
            let atom_energy = -triple_energy / 3.0;
            edge_energy += atom_energy;
            out.energies[k] += atom_energy;
            if G {
                let posk = mol.positions[k];
                let vik = [posk.x - posi.x, posk.y - posi.y, posk.z - posi.z];
                let vjk = [posk.x - posj.x, posk.y - posj.y, posk.z - posj.z];
                let dd = -2.0 * exponent * power * damping * damping;
                let dij = super::atm::angular_derivative(r2ij, r2jk, r2ik, d5);
                let dik = super::atm::angular_derivative(r2ik, r2jk, r2ij, d5);
                let djk = super::atm::angular_derivative(r2jk, r2ik, r2ij, d5);
                let fij = c9 * (-dij * damping + angular * dd) / r2ij;
                let fik = c9 * (-dik * damping + angular * dd) / r2ik;
                let fjk = c9 * (-djk * damping + angular * dd) / r2jk;
                let g_ij = vij.map(|v| fij * v);
                let g_ik = vik.map(|v| fik * v);
                let g_jk = vjk.map(|v| fjk * v);
                for c in 0..3 {
                    gi[c] -= g_ij[c] + g_ik[c];
                    gj[c] += g_ij[c] - g_jk[c];
                    out.gradient[k][c] += g_ik[c] + g_jk[c];
                }
                for r in 0..3 {
                    for c in 0..3 {
                        out.sigma[r][c] += g_ij[r] * vij[c] + g_ik[r] * vik[c] + g_jk[r] * vjk[c];
                    }
                }
                di -= 0.5 * triple_energy * (dc6[i * n + j] / c6ij + dc6[i * n + k] / c6ik);
                dj -= 0.5 * triple_energy * (dc6[j * n + i] / c6ij + dc6[j * n + k] / c6jk);
                out.dedcn[k] -=
                    0.5 * triple_energy * (dc6[k * n + i] / c6ik + dc6[k * n + j] / c6jk);
            }
        }
        out.energies[i] += edge_energy;
        out.energies[j] += edge_energy;
        if G {
            out.dedcn[i] += di;
            out.dedcn[j] += dj;
            for c in 0..3 {
                out.gradient[i][c] += gi[c];
                out.gradient[j][c] += gj[c];
            }
        }
    }
    out
}
