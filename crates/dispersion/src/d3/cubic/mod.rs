#![allow(missing_docs)]
//! Image-resolved third derivatives of the complete BJ and ATM energy.
mod tape;
use crate::d3::{D3Cutoff, D3Parameters, Error, Result};
use mctc::io::Structure;
use crate::d3::geometry::{bj_reference_data, lattice_translations_with_indices, BjReferenceData};
use std::collections::{BTreeMap, BTreeSet};
use tape::Tape;

type Site = (usize, [i32; 3]);
/// Sparse cubic block key `(sites, [image_j, image_k])`.
pub type D3CubicKey = ([usize; 3], [[i32; 3]; 2]);
/// Sparse map of image-resolved D3(BJ) third derivatives in Hartree/Bohr^3.
pub type D3CubicBlocks = BTreeMap<D3CubicKey, [f64; 27]>;
fn add(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    std::array::from_fn(|i| a[i] + b[i])
}
fn sub(a: [i32; 3], b: [i32; 3]) -> [i32; 3] {
    std::array::from_fn(|i| a[i] - b[i])
}
type Edge = (Site, f64);
struct Geometry<'a> {
    structure: &'a Structure,
    z: Vec<usize>,
    neighbors: Vec<Vec<Edge>>,
    refs: BTreeMap<(usize, usize), BjReferenceData>,
    weights: Vec<Vec<[f64; 4]>>,
    cut: D3Cutoff,
    p: D3Parameters,
    memory_budget_bytes: u64,
}
// Quotient-rule derivatives of normalized Gaussian reference weights at this CN.
fn weights(cn: f64, refs: &[f64]) -> Vec<[f64; 4]> {
    let peak = refs
        .iter()
        .map(|r| -4. * (cn - r).powi(2))
        .fold(f64::NEG_INFINITY, f64::max);
    let mut w: Vec<_> = refs
        .iter()
        .map(|r| {
            let d = cn - r;
            let v = (-4. * d * d - peak).exp();
            let a = -8. * d;
            [v, a * v, (a * a - 8.) * v, (a * a * a - 24. * a) * v]
        })
        .collect();
    let s: [f64; 4] = std::array::from_fn(|i| w.iter().map(|r| r[i]).sum());
    for row in &mut w {
        row[0] /= s[0];
        row[1] = (row[1] - row[0] * s[1]) / s[0];
        row[2] = (row[2] - 2. * row[1] * s[1] - row[0] * s[2]) / s[0];
        row[3] = (row[3] - 3. * row[2] * s[1] - 3. * row[1] * s[2] - row[0] * s[3]) / s[0];
    }
    w
}
impl<'a> Geometry<'a> {
    fn new(
        s: &'a Structure,
        cut: D3Cutoff,
        p: D3Parameters,
        memory_budget_bytes: u64,
    ) -> Result<Self> {
        let z: Vec<_> = s
            .elements
            .iter()
            .map(|e| e.atomic_number() as usize)
            .collect();
        let mut refs = BTreeMap::new();
        let elements: BTreeSet<_> = z.iter().copied().collect();
        for &i in &elements {
            for &j in &elements {
                refs.insert(
                    (i, j),
                    bj_reference_data(i, j).ok_or_else(|| {
                        Error::InvalidInput("D3 element reference data".into())
                    })?,
                );
            }
        }
        let radius =
            cut.coordination
                .max(cut.two_body)
                .max(if p.s9 != 0. { cut.three_body } else { 0. });
        let images = lattice_translations_with_indices(s, radius).map_err(Error::InvalidInput)?;
        let mut neighbors = vec![Vec::new(); z.len()];
        let mut ws = Vec::new();
        for (i, pi) in s.positions.iter().enumerate() {
            let mut cn = 0.;
            for (j, pj) in s.positions.iter().enumerate() {
                for &(r, v) in &images {
                    let d = (0..3).map(|k| (pj[k] + v[k] - pi[k]).powi(2)).sum::<f64>();
                    if d < 1e-12 || d > radius * radius {
                        continue;
                    }
                    neighbors[i].push(((j, r), d));
                    if d <= cut.coordination.powi(2) {
                        let rc = refs[&(z[i], z[i])].covalent_radius
                            + refs[&(z[j], z[j])].covalent_radius;
                        cn += 1. / (1. + (16. * (1. - rc / d.sqrt())).exp());
                    }
                }
            }
            ws.push(weights(cn, &refs[&(z[i], z[i])].cn));
        }
        Ok(Self {
            structure: s,
            z,
            neighbors,
            refs,
            weights: ws,
            cut,
            p,
            memory_budget_bytes,
        })
    }
    fn position(&self, s: Site) -> [f64; 3] {
        std::array::from_fn(|i| {
            self.structure.positions[s.0][i]
                + self.structure.lattice.as_ref().map_or(0., |l| {
                    (0..3).map(|j| l.vectors[(i, j)] * f64::from(s.1[j])).sum()
                })
        })
    }
    fn coefficients(&self, a: usize, b: usize) -> [f64; 10] {
        let c = &self.refs[&(self.z[a], self.z[b])].c6;
        [
            (0, 0),
            (1, 0),
            (0, 1),
            (2, 0),
            (1, 1),
            (0, 2),
            (3, 0),
            (2, 1),
            (1, 2),
            (0, 3),
        ]
        .map(|(u, v)| {
            self.weights[a]
                .iter()
                .enumerate()
                .flat_map(|(i, x)| {
                    self.weights[b]
                        .iter()
                        .enumerate()
                        .map(move |(j, y)| x[u] * y[v] * c[i][j])
                })
                .sum()
        })
    }
    fn graph(&self, i: usize) -> Result<(Tape, usize, Vec<Site>)> {
        let center = (i, [0; 3]);
        let pair = self.cut.two_body.powi(2);
        let atm = if self.p.s9 == 0. {
            0.
        } else {
            self.cut.three_body.powi(2)
        };
        let near: Vec<_> = self.neighbors[i]
            .iter()
            .filter(|(_, d)| *d <= pair.max(atm))
            .copied()
            .collect();
        let mut vertices: BTreeSet<_> = near.iter().map(|x| x.0).collect();
        vertices.insert(center);
        let mut support = vertices.clone();
        let mut cn_edges = 0u128;
        for &(j, r) in &vertices {
            for &((k, s), d) in &self.neighbors[j] {
                if d <= self.cut.coordination.powi(2) {
                    cn_edges += 1;
                    support.insert((k, add(r, s)));
                }
            }
        }
        let sites: Vec<_> = support.into_iter().collect();
        // Each distance takes nine scalar nodes. Budget all candidate triangles before
        // recording. Shared distance and C6 nodes lower the actual count.
        let n_atm = near.iter().filter(|(_, r2)| *r2 <= atm).count() as u128;
        let triangles = n_atm * n_atm.saturating_sub(1) / 2;
        let upper =
            3 * sites.len() as u128 + 1 + 15 * cn_edges + 20 * near.len() as u128 + 36 * triangles;
        if 2 * upper * Tape::bytes_per_node() as u128 > self.memory_budget_bytes as u128 {
            return Err(Error::InvalidInput(format!(
                "D3 cubic tape for center {i} exceeds available memory"
            )));
        }
        let index: BTreeMap<_, _> = sites
            .iter()
            .copied()
            .enumerate()
            .map(|(i, s)| (s, i))
            .collect();
        let mut t = Tape::new(sites.iter().flat_map(|&s| self.position(s)).collect());
        let zero = t.offset(0, 0., 0.);
        let mut distances = BTreeMap::new();
        let mut squared = |t: &mut Tape, a: Site, b: Site| {
            let (i, j) = (index[&a], index[&b]);
            let key = (i.min(j), i.max(j));
            *distances.entry(key).or_insert_with(|| {
                let mut value = zero;
                for k in 0..3 {
                    let d = t.linear(3 * i + k, 1., 3 * j + k, -1., 0.);
                    let d2 = t.mul(d, d);
                    value = t.linear(value, 1., d2, 1., 0.);
                }
                value
            })
        };
        let mut cn = BTreeMap::new();
        for &a in &vertices {
            let mut c = zero;
            for &((j, r), d) in &self.neighbors[a.0] {
                if d > self.cut.coordination.powi(2) {
                    continue;
                }
                let b = (j, add(r, a.1));
                let r2 = squared(&mut t, a, b);
                let rc = self.refs[&(self.z[a.0], self.z[a.0])].covalent_radius
                    + self.refs[&(self.z[j], self.z[j])].covalent_radius;
                let inv = t.pow(r2, -0.5);
                let arg = t.offset(inv, -16. * rc, 16.);
                let exp = t.exp(arg);
                let denom = t.offset(exp, 1., 1.);
                let val = t.pow(denom, -1.);
                c = t.linear(c, 1., val, 1., 0.);
            }
            cn.insert(a, c);
        }
        let mut coefficients = BTreeMap::new();
        let mut c6 = |t: &mut Tape, a: Site, b: Site| {
            let key = (a.min(b), a.max(b));
            *coefficients
                .entry(key)
                .or_insert_with(|| t.binary(cn[&a], cn[&b], self.coefficients(a.0, b.0)))
        };
        let mut energy = zero;
        for (u, &(j, dj)) in near.iter().enumerate() {
            let a = squared(&mut t, center, j);
            let cij = c6(&mut t, center, j);
            let ij = &self.refs[&(self.z[i], self.z[j.0])];
            if dj <= pair {
                let r0 = self.p.a1 * ij.c8_over_c6.sqrt() + self.p.a2;
                let mut e = zero;
                for (order, factor) in [(6, self.p.s6), (8, self.p.s8 * ij.c8_over_c6)] {
                    let x = t.pow(a, f64::from(order) / 2.);
                    let den = t.offset(x, 1., r0.powi(order));
                    let inv = t.pow(den, -1.);
                    e = t.linear(e, 1., inv, -0.5 * factor, 0.);
                }
                let e = t.mul(cij, e);
                energy = t.linear(energy, 1., e, 1., 0.);
            }
            if dj > atm {
                continue;
            }
            for &(k, dk) in &near[..u] {
                if dk > atm {
                    continue;
                }
                let pj = self.position(j);
                let pk = self.position(k);
                let dist = (0..3).map(|s| (pj[s] - pk[s]).powi(2)).sum::<f64>();
                if dist < 1e-12 || dist > atm {
                    continue;
                }
                let b = squared(&mut t, center, k);
                let c = squared(&mut t, j, k);
                let ab = t.mul(a, b);
                let abc = t.mul(ab, c);
                let sum = t.linear(a, 1., b, 1., 0.);
                let x = t.linear(sum, 1., c, -1., 0.);
                let dif = t.linear(a, 1., b, -1., 0.);
                let y = t.linear(c, 1., dif, 1., 0.);
                let z = t.linear(c, 1., dif, -1., 0.);
                let xy = t.mul(x, y);
                let xyz = t.mul(xy, z);
                let inverse = t.pow(abc, -1.);
                let cos = t.mul(xyz, inverse);
                let angular = t.offset(cos, 3. / 8., 1.);
                let r0 = (4f64 / 3.).powi(3)
                    * ij.vdw_radius
                    * self.refs[&(self.z[i], self.z[k.0])].vdw_radius
                    * self.refs[&(self.z[j.0], self.z[k.0])].vdw_radius;
                let arg = t.offset(inverse, r0 * r0, 0.);
                let pow = t.pow(arg, (self.p.alp + 2.) / 6.);
                let den = t.offset(pow, 6., 1.);
                let damp = t.pow(den, -1.);
                let radial = t.pow(abc, -1.5);
                let cik = c6(&mut t, center, k);
                let cjk = c6(&mut t, j, k);
                let cp = t.mul(cij, cik);
                let cp = t.mul(cp, cjk);
                let c9 = t.pow(cp, 0.5);
                let w = t.mul(angular, radial);
                let w = t.mul(w, damp);
                let w = t.mul(w, c9);
                energy = t.linear(energy, 1., w, self.p.s9 / 3., 0.);
            }
        }
        Ok((t, energy, sites))
    }
}

fn emit(blocks: &mut D3CubicBlocks, sites: &[Site], coords: [usize; 3], value: f64) {
    let s = coords.map(|c| sites[c / 3]);
    let key = (
        s.map(|(a, _)| a),
        [sub(s[1].1, s[0].1), sub(s[2].1, s[0].1)],
    );
    blocks.entry(key).or_insert([0.; 27])
        [9 * (coords[0] % 3) + 3 * (coords[1] % 3) + coords[2] % 3] += value;
}

impl Geometry<'_> {
    fn accumulate(&self, center: usize, sides: Option<&[u8]>, out: &mut D3CubicBlocks) -> Result<f64> {
        let (t, energy, sites) = self.graph(center)?;
        let value = t.val(energy);
        if !value.is_finite() {
            return Err(Error::InvalidInput("nonfinite D3 local energy".into()));
        }
        if sides.is_some_and(|s| sites.iter().all(|a| s[a.0] == s[center])) {
            return Ok(value);
        }
        let d = t.derivatives(energy);
        let mut forward = d.workspace();
        let mut adj = d.workspace();
        let bytes = 16u128 * t.leaves as u128 * adj.len() as u128;
        if bytes > self.memory_budget_bytes as u128 {
            return Err(Error::InvalidInput(format!(
                "D3 cubic directional planes require {bytes} bytes"
            )));
        }
        let dirs: Vec<_> = (0..t.leaves).map(|i| d.direction(i)).collect();
        for i in 0..t.leaves {
            if sides.is_some_and(|s| s[sites[i / 3].0] != 0) {
                continue;
            }
            for j in 0..t.leaves {
                if sides.map_or(j < i, |s| s[sites[j / 3].0] != 1) {
                    continue;
                }
                d.column(&dirs[i], &dirs[j], &mut forward, &mut adj);
                for (k, &v) in adj[..t.leaves].iter().enumerate() {
                    if v == 0. {
                        continue;
                    }
                    if !v.is_finite() {
                        return Err(Error::InvalidInput("nonfinite analytic D3 cubic".into()));
                    }
                    if let Some(s) = sides {
                        // Each ordering has exactly one fixed cross pair with the
                        // two same-side coordinates in their specified order.
                        let perms = if s[sites[k / 3].0] == 0 {
                            [[i, j, k], [i, k, j], [j, i, k]]
                        } else {
                            [[i, j, k], [j, i, k], [j, k, i]]
                        };
                        for ix in perms {
                            emit(out, &sites, ix, v);
                        }
                    } else {
                        emit(out, &sites, [i, j, k], v);
                        if i != j {
                            emit(out, &sites, [j, i, k], v);
                        }
                    }
                }
            }
        }
        Ok(value)
    }
}


/// Compute image-resolved third derivatives of the complete D3(BJ)+ATM energy.
///
/// Returns `(local_energy_hartree, blocks)` for `center in centers[0]..centers[1]`.
pub fn d3_bj_cubic_blocks(
    structure: &Structure,
    cutoff: D3Cutoff,
    parameters: D3Parameters,
    sides: Option<&[u8]>,
    centers: [usize; 2],
    memory_budget_bytes: Option<u64>,
) -> Result<(f64, D3CubicBlocks)> {
    let n = structure.natoms;
    if centers[0] > centers[1] || centers[1] > n {
        return Err(Error::InvalidInput("invalid D3 cubic center range".into()));
    }
    if let Some(s) = sides {
        if s.len() != n {
            return Err(Error::InvalidInput("D3 cubic side mask length mismatch".into()));
        }
    }
    let budget = memory_budget_bytes.unwrap_or(16 * 1024 * 1024 * 1024);
    let g = Geometry::new(structure, cutoff, parameters, budget)?;
    let mut blocks = D3CubicBlocks::new();
    let mut energy = 0.0;
    for center in centers[0]..centers[1] {
        energy += g.accumulate(center, sides, &mut blocks)?;
    }
    Ok((energy, blocks))
}
