use crate::engine::md_eri::{hermite_count, HermiteCoulomb, PrimitiveEt};
use crate::engine::os::{GridCoulombPair, GridPacket, GRID_LANES};
use crate::{Basis, BlockColumns, GridExchangePlan};
use std::collections::BTreeMap;

struct Pair {
    potential: GridCoulombPair,
    columns: Vec<usize>,
    ids: [usize; 2],
    first: usize,
}

struct FarPair {
    index: usize,
    radius2: f64,
    moments: Vec<Vec<(usize, f64)>>,
}

struct Center {
    xyz: [f64; 3],
    field: HermiteCoulomb,
    pairs: Vec<FarPair>,
}

/// Screened Coulomb integrals in the physical AO basis. Each retained pair serves both matrix triangles.
pub struct CoulombSamples {
    shells: Vec<Pair>,
    entries: Vec<[usize; 2]>,
    centers: Vec<Center>,
    distributed: Vec<usize>,
}

impl CoulombSamples {
    pub fn new(basis: &Basis) -> Self {
        let directory = GridExchangePlan::new(basis, 0);
        let mut columns = BlockColumns::default();
        let mut offsets = basis.offsets();
        offsets.push(basis.nao());
        let mut shells = Vec::new();
        let mut entries = Vec::new();
        let mut groups = BTreeMap::<([u64; 3], usize), Vec<FarPair>>::new();
        let mut distributed = Vec::new();
        for (i, a) in basis.shells().iter().enumerate() {
            directory.reach_columns(&mut columns, &[i as u32]);
            for (_, run) in columns.runs() {
                let start = offsets.binary_search(&run.start).unwrap();
                let stop = offsets.binary_search(&run.end).unwrap().min(i + 1);
                for j in start..stop {
                    let b = &basis.shells()[j];
                    let prims = super::eri::cosx_primitives(a, b, false);
                    let mut potential =
                        GridCoulombPair::new(a.l(), b.l(), a.center(), b.center(), &prims);
                    potential.transform_outputs(a, b);
                    let mut kept = Vec::new();
                    let first = entries.len();
                    for u in 0..a.n_func() {
                        for v in 0..b.n_func() {
                            if i != j || u >= v {
                                entries.push([offsets[i] + u, offsets[j] + v]);
                                kept.push(u * b.n_func() + v);
                            }
                        }
                    }
                    let products = super::cosx_products(a, b, false);
                    let l = a.l() + b.l();
                    if let Some(p) = products.first().filter(|p| {
                        (a.center() == b.center() || products.len() > 1)
                            && products.iter().all(|q| q.point[..3] == p.point[..3])
                    }) {
                        let xyz = [p.point[0], p.point[1], p.point[2]];
                        let least = products
                            .iter()
                            .map(|p| p.point[3])
                            .fold(f64::INFINITY, f64::min);
                        let transform = |s: &crate::Shell, f: usize, c: usize| {
                            crate::shell_transform_ref(s)
                                .map_or(f64::from(f == c), |m| m[f * s.n_cart() + c])
                        };
                        let mut moment = vec![vec![0.; hermite_count(l)]; kept.len()];
                        for p in &products {
                            let mass = (std::f64::consts::PI / p.point[3]).powf(1.5);
                            let et = PrimitiveEt::from_product(
                                a.l(),
                                b.l(),
                                p.point[3],
                                p.pa,
                                p.pb,
                                p.coefficient * mass,
                            );
                            for (&col, m) in kept.iter().zip(&mut moment) {
                                let (u, v) = (col / b.n_func(), col % b.n_func());
                                let cart = (0..a.n_cart() * b.n_cart())
                                    .map(|k| {
                                        transform(a, u, k / b.n_cart())
                                            * transform(b, v, k % b.n_cart())
                                    })
                                    .collect::<Vec<_>>();
                                for (dst, c) in m.iter_mut().zip(et.forward(&cart)) {
                                    *dst += c;
                                }
                            }
                        }
                        let moments = moment
                            .into_iter()
                            .map(|m| {
                                m.into_iter()
                                    .enumerate()
                                    .filter(|(_, v)| *v != 0.)
                                    .collect()
                            })
                            .collect();
                        // For l <= 14, 36 + 4l exceeds the half-ulp Boys tail cutoff.
                        groups
                            .entry((xyz.map(f64::to_bits), l))
                            .or_default()
                            .push(FarPair {
                                index: shells.len(),
                                radius2: (36. + 4. * l as f64) / least,
                                moments,
                            });
                    } else {
                        distributed.push(shells.len());
                    }
                    shells.push(Pair {
                        potential,
                        columns: kept,
                        ids: [i, j],
                        first,
                    });
                }
            }
        }
        let centers = groups
            .into_iter()
            .map(|((xyz, l), pairs)| Center {
                xyz: xyz.map(f64::from_bits),
                field: HermiteCoulomb::new(l),
                pairs,
            })
            .collect();
        Self {
            shells,
            entries,
            centers,
            distributed,
        }
    }

    pub fn sample(&self, points: &[[f64; 3]]) -> Vec<f64> {
        let g = points.len();
        let mut values = vec![0.; self.entries.len() * g];
        let mut scratch = GridPacket::default();
        let mut base = 0;
        for pair in &self.shells {
            for (part, chunk) in points.chunks(GRID_LANES).enumerate() {
                let coords = std::array::from_fn(|i| chunk[i.min(chunk.len() - 1)]);
                pair.potential
                    .evaluate_packet(&coords, [1., 0.], 0., &mut scratch);
                for (i, &col) in pair.columns.iter().enumerate() {
                    let off = (base + i) * g + part * GRID_LANES;
                    values[off..off + chunk.len()]
                        .copy_from_slice(&scratch.values[col][..chunk.len()]);
                }
            }
            base += pair.columns.len();
        }
        values
    }

    pub fn moments(&self, basis: &Basis) -> Result<super::LondonMoments, crate::IntegralError> {
        super::LondonMoments::new(basis, self.shells.iter().map(|shell| shell.ids))
    }

    /// Apply each symmetric AO pair to all fields while its quadrature lanes are live.
    pub fn apply_points(&self, points: &[[f64; 3]], fields: &[f64], n: usize) -> Vec<f64> {
        let g = points.len();
        let mut out = vec![0.; fields.len()];
        if g == 0 || n == 0 {
            return out;
        }
        let sets = fields.len() / (g * n);
        let mut input = vec![[0.; GRID_LANES]; sets * n];
        let mut action = vec![[0.; GRID_LANES]; sets * n];
        let mut scratch = GridPacket::default();
        let (mut field, mut work, mut boys) = (Vec::new(), Vec::new(), Vec::new());
        let mut radial = Vec::new();
        for (part, chunk) in points.chunks(GRID_LANES).enumerate() {
            let start = GRID_LANES * part;
            let count = chunk.len();
            let coords = std::array::from_fn(|i| chunk[i.min(count - 1)]);
            for (k, plane) in fields.chunks_exact(n * g).enumerate() {
                for (a, row) in plane.chunks_exact(g).enumerate() {
                    input[a * sets + k][..count].copy_from_slice(&row[start..start + count]);
                }
            }
            action.fill([0.; GRID_LANES]);
            // Each AO owns adjacent field vectors. Both pair orientations reuse
            // the same integral vector while the point packet is in cache.
            let mut accumulate = |[i, j]: [usize; 2], v: &[f64; GRID_LANES]| {
                let mut add = |a: usize, b: usize| {
                    for (y, x) in action[a * sets..(a + 1) * sets]
                        .iter_mut()
                        .zip(&input[b * sets..])
                    {
                        for lane in 0..GRID_LANES {
                            y[lane] += x[lane] * v[lane];
                        }
                    }
                };
                add(i, j);
                if i != j {
                    add(j, i);
                }
            };
            for &id in &self.distributed {
                let pair = &self.shells[id];
                pair.potential
                    .evaluate_packet(&coords, [1., 0.], 0., &mut scratch);
                for (&ij, &col) in self.entries[pair.first..].iter().zip(&pair.columns) {
                    accumulate(ij, &scratch.values[col]);
                }
            }
            for center in &self.centers {
                let pq = coords.map(|r| std::array::from_fn(|j| center.xyz[j] - r[j]));
                let rr = pq
                    .iter()
                    .map(|r| r.iter().map(|v| v * v).sum::<f64>())
                    .fold(f64::INFINITY, f64::min);
                let mut ready = false;
                for f in &center.pairs {
                    let pair = &self.shells[f.index];
                    if rr < f.radius2 {
                        pair.potential
                            .evaluate_packet(&coords, [1., 0.], 0., &mut scratch);
                        for (&ij, &col) in self.entries[pair.first..].iter().zip(&pair.columns) {
                            accumulate(ij, &scratch.values[col]);
                        }
                        continue;
                    }
                    if !ready {
                        radial.resize(hermite_count(center.field.order()), [0.; GRID_LANES]);
                        for (i, packet) in pq.chunks_exact(4).enumerate() {
                            center.field.point_lanes(
                                packet.try_into().unwrap(),
                                [1.; 4],
                                &mut field,
                                &mut work,
                                &mut boys,
                            );
                            for (h, src) in radial.iter_mut().zip(&field) {
                                h[4 * i..4 * i + 4].copy_from_slice(src);
                            }
                        }
                        ready = true;
                    }
                    for (&ij, moments) in self.entries[pair.first..].iter().zip(&f.moments) {
                        let mut v = [0.; GRID_LANES];
                        for &(h, c) in moments {
                            for (dst, val) in v.iter_mut().zip(radial[h]) {
                                *dst += c * val;
                            }
                        }
                        accumulate(ij, &v);
                    }
                }
            }
            for (k, plane) in out.chunks_exact_mut(n * g).enumerate() {
                for (a, row) in plane.chunks_exact_mut(g).enumerate() {
                    row[start..start + count].copy_from_slice(&action[a * sets + k][..count]);
                }
            }
        }
        out
    }

    /// Fields and actions use AO-major contiguous grid rows for each direction.
    pub fn apply(&self, values: &[f64], fields: &[f64], n: usize, g: usize) -> Vec<f64> {
        let sets = fields.len() / (n * g);
        let mut out = vec![0.; fields.len()];
        for (&[i, j], v) in self.entries.iter().zip(values.chunks_exact(g)) {
            for k in 0..sets {
                let a = (k * n + i) * g;
                let b = (k * n + j) * g;
                for ((y, x), q) in out[a..a + g].iter_mut().zip(&fields[b..b + g]).zip(v) {
                    *y += x * q;
                }
                if i != j {
                    for ((y, x), q) in out[b..b + g].iter_mut().zip(&fields[a..a + g]).zip(v) {
                        *y += x * q;
                    }
                }
            }
        }
        out
    }
}
