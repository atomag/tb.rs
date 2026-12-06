use rayon::prelude::*;
use std::collections::BTreeMap;

use super::polynomial::{derivative, kinetic, location, pair_size, shifted, Linear, Power};
use super::{axis, check_degree, cross, difference};
use crate::engine::os::{nuclear_into, overlap_into, Prim};
use crate::integrals::{place_block, to_func_1e};
use crate::math::am::{cart_components, n_cart};
use crate::{Basis, IntegralError};

type Matrix = Vec<f64>;
type Tensor = [[Matrix; 3]; 3];

/// Row-major AO derivatives. First derivatives store the imaginary part.
#[derive(Debug)]
pub struct LondonOne {
    pub overlap: [Matrix; 3],
    pub core: [Matrix; 3],
    pub overlap_bb: Tensor,
    pub core_bb: Tensor,
}

/// One point magnetic dipole. The factors of the fine structure constant
/// are omitted. The outer index of the mixed derivative is the field axis.
#[derive(Debug)]
pub struct NuclearDipole {
    pub pso: [Matrix; 3],
    pub mixed: Tensor,
}

/// Half-overlap derivatives for the occupied-orbital Berry curvature.
/// Nuclear coordinates use atom-major Cartesian order. Field and mixed
/// derivatives store the imaginary part.
#[derive(Debug)]
pub struct LondonConnection {
    /// Global AO row indices for each atom's nuclear derivative blocks.
    pub atom_rows: Vec<Vec<usize>>,
    pub nuclear_bra: Vec<Matrix>,
    pub field_ket: [Matrix; 3],
    pub mixed: Vec<[Matrix; 3]>,
}

struct Pair<'a> {
    bra: Prim,
    ket: Prim,
    charges: &'a [([f64; 3], f64)],
    blocks: BTreeMap<(usize, usize, usize), Vec<f64>>,
}

impl Pair<'_> {
    // Kernel 0 is overlap. Kernel 1 is the complete nuclear attraction.
    // Higher kernels are positive 1/r integrals at the indicated nucleus.
    fn integral(&mut self, a: Power, b: Power, kernel: usize) -> f64 {
        if kernel == 1 && self.charges.is_empty() {
            return 0.;
        }
        let (la, ia) = location(a);
        let (lb, ib) = location(b);
        let block = self.blocks.entry((la, lb, kernel)).or_insert_with(|| {
            let a = shifted(self.bra, la);
            let b = shifted(self.ket, lb);
            let mut block = vec![0.0; pair_size(la, lb)];
            match kernel {
                0 => overlap_into(a, b, 1.0, &mut block),
                1 => nuclear_into(a, b, self.charges, 1.0, &mut block),
                _ => nuclear_into(a, b, &[(self.charges[kernel - 2].0, -1.0)], 1.0, &mut block),
            }
            block
        });
        block[ia * n_cart(lb) + ib]
    }

    fn contract(&mut self, a: &[(Power, f64)], b: &[(Power, f64)], kernel: usize) -> f64 {
        let mut value = 0.0;
        for &(a, ca) in a {
            for &(b, cb) in b {
                value += ca * cb * self.integral(a, b, kernel);
            }
        }
        value
    }

    // Integration by parts gives integral f (r-C)_j/r^3 = integral (df/dr_j)/r.
    // The surface term at C vanishes as the exclusion sphere shrinks.
    fn dipole(&mut self, a: Power, b: &[(Power, f64)], j: usize, nucleus: usize) -> f64 {
        let bra = [(a, 1.0)];
        let da = derivative(&bra, self.bra.exp, j);
        let db = derivative(b, self.ket.exp, j);
        self.contract(&da, b, nucleus + 2) + self.contract(&bra, &db, nucleus + 2)
    }
}

fn phase(a: [f64; 3], b: [f64; 3], k: usize) -> Linear {
    Linear::about(cross(axis(k), difference(a, b)).map(|x| x * 0.5), b)
}

fn potential(k: usize, j: usize) -> Linear {
    Linear::about(cross(axis(j), axis(k)).map(|x| x * 0.5), [0.0; 3])
}

fn pair_rows(
    basis: &Basis,
    charges: &[([f64; 3], f64)],
    rows: usize,
    skew_rows: Option<usize>,
    fill: impl Fn(usize, &mut Pair<'_>, Power, Power, &mut [f64]) + Sync,
) -> Vec<Matrix> {
    let n = basis.nao();
    let offsets = basis.offsets();
    let slabs: Vec<_> = basis
        .shells()
        .par_iter()
        .enumerate()
        .map(|(i, a)| {
            let mut result = vec![vec![0.0; a.n_func() * n]; rows];
            let mut values = vec![0.0; rows];
            let count = if skew_rows.is_some() {
                i + 1
            } else {
                basis.shells().len()
            };
            for (j, b) in basis.shells()[..count].iter().enumerate() {
                let mut block = vec![vec![0.0; a.n_cart() * b.n_cart()]; rows];
                for p in 0..a.n_prim() {
                    for q in 0..b.n_prim() {
                        let mut pair = Pair {
                            bra: a.prim(p),
                            ket: b.prim(q),
                            charges,
                            blocks: BTreeMap::new(),
                        };
                        let weight = a.primitive_coeff(p) * b.primitive_coeff(q);
                        for (u, &ap) in cart_components(a.l()).iter().enumerate() {
                            for (v, &bp) in cart_components(b.l()).iter().enumerate() {
                                values.fill(0.0);
                                fill(i, &mut pair, ap, bp, &mut values);
                                for (row, value) in block.iter_mut().zip(&values) {
                                    row[u * b.n_cart() + v] += weight * value;
                                }
                            }
                        }
                    }
                }
                for (out, row) in result.iter_mut().zip(block) {
                    let row = to_func_1e(row, a, b);
                    place_block(out, n, 0, offsets[j], &row, b.n_func());
                }
            }
            result
        })
        .collect();
    let mut result = vec![Vec::with_capacity(n * n); rows];
    for slab in slabs {
        for (out, values) in result.iter_mut().zip(slab) {
            out.extend(values);
        }
    }
    if let Some(skew) = skew_rows {
        for (axis, row) in result.iter_mut().enumerate() {
            let sign = if axis < skew { -1. } else { 1. };
            for (i, a) in basis.shells().iter().enumerate() {
                for u in offsets[i]..offsets[i] + a.n_func() {
                    for v in 0..offsets[i] {
                        row[v * n + u] = sign * row[u * n + v];
                    }
                    for v in offsets[i]..=u {
                        let x = 0.5 * (row[u * n + v] + sign * row[v * n + u]);
                        row[u * n + v] = x;
                        row[v * n + u] = sign * x;
                    }
                }
            }
        }
    }
    result
}

fn project(matrix: &mut [f64], n: usize, sign: f64) {
    for i in 0..n {
        for j in 0..=i {
            let value = 0.5 * (matrix[i * n + j] + sign * matrix[j * n + i]);
            matrix[i * n + j] = value;
            matrix[j * n + i] = sign * value;
        }
    }
}

impl Basis {
    /// Build the magnetic overlap and core operators for point charges.
    pub fn london_one(&self, charges: &[([f64; 3], f64)]) -> Result<LondonOne, IntegralError> {
        check_degree(self, 4)?;
        let rows = pair_rows(self, charges, 24, Some(6), |_, pair, a, b, out| {
            let qa = [(a, 1.0)];
            let qb = [(b, 1.0)];
            let phase =
                std::array::from_fn::<_, 3, _>(|k| phase(pair.bra.center, pair.ket.center, k));
            let t = kinetic(b, pair.ket.exp);
            let grad = std::array::from_fn::<_, 3, _>(|j| derivative(&qb, pair.ket.exp, j));
            // Removing the ket phase changes A to B × (r - R_ket)/2.
            // The linear kinetic operator is -i A_ket ⋅ grad.
            let z = std::array::from_fn::<Vec<_>, 3, _>(|k| {
                (0..3)
                    .flat_map(|j| potential(k, j).times(&grad[j]))
                    .collect()
            });
            for k in 0..3 {
                let q = phase[k].times(&qb);
                out[k] = pair.contract(&qa, &q, 0);
                out[3 + k] = pair.contract(&qa, &phase[k].times(&t), 0) + pair.contract(&qa, &q, 1)
                    - pair.contract(&qa, &z[k], 0);
                for l in k..3 {
                    let qq = phase[l].times(&q);
                    out[6 + 3 * k + l] = -pair.contract(&qa, &qq, 0);
                    let dia: Vec<_> = (0..3)
                        .flat_map(|j| potential(k, j).times(&potential(l, j).times(&qb)))
                        .collect();
                    out[15 + 3 * k + l] =
                        -pair.contract(&qa, &phase[k].times(&phase[l].times(&t)), 0)
                            - pair.contract(&qa, &qq, 1)
                            + pair.contract(&qa, &phase[k].times(&z[l]), 0)
                            + pair.contract(&qa, &phase[l].times(&z[k]), 0)
                            + pair.contract(&qa, &dia, 0);
                    out[6 + 3 * l + k] = out[6 + 3 * k + l];
                    out[15 + 3 * l + k] = out[15 + 3 * k + l];
                }
            }
        });
        let mut rows = rows.into_iter();
        let mut next = || rows.next().expect("magnetic AO row");
        Ok(LondonOne {
            overlap: std::array::from_fn(|_| next()),
            core: std::array::from_fn(|_| next()),
            overlap_bb: std::array::from_fn(|_| std::array::from_fn(|_| next())),
            core_bb: std::array::from_fn(|_| std::array::from_fn(|_| next())),
        })
    }

    /// Build the three dipole operators for one nucleus.
    pub fn london_dipole(&self, center: [f64; 3]) -> Result<NuclearDipole, IntegralError> {
        check_degree(self, 4)?;
        let mut rows = pair_rows(self, &[(center, 1.0)], 12, None, |_, pair, a, b, out| {
            let qb = [(b, 1.0)];
            let phase =
                std::array::from_fn::<_, 3, _>(|k| phase(pair.bra.center, pair.ket.center, k));
            let grad = std::array::from_fn::<_, 3, _>(|j| derivative(&qb, pair.ket.exp, j));
            {
                let nucleus = 0;
                for m in 0..3 {
                    let j = (m + 1) % 3;
                    let l = (m + 2) % 3;
                    out[m] = -pair.dipole(a, &grad[l], j, nucleus)
                        + pair.dipole(a, &grad[j], l, nucleus);
                    for k in 0..3 {
                        let mut first = phase[k].times(&grad[l]);
                        first.extend(potential(k, l).times(&qb));
                        let mut second = phase[k].times(&grad[j]);
                        second.extend(potential(k, j).times(&qb));
                        out[3 + 3 * k + m] = pair.dipole(a, &first, j, nucleus)
                            - pair.dipole(a, &second, l, nucleus);
                    }
                }
            }
        });
        for (i, row) in rows.iter_mut().enumerate() {
            project(row, self.nao(), if i < 3 { -1.0 } else { 1.0 });
        }
        let mut rows = rows.into_iter();
        Ok(NuclearDipole {
            pso: std::array::from_fn(|_| rows.next().unwrap()),
            mixed: std::array::from_fn(|_| std::array::from_fn(|_| rows.next().unwrap())),
        })
    }

    /// Build the AO connections in molecular atom order.
    pub fn london_connection(
        &self,
        atoms: &[[f64; 3]],
        origin: [f64; 3],
    ) -> Result<LondonConnection, IntegralError> {
        check_degree(self, 1)?;
        let owners = self
            .shells()
            .iter()
            .map(|shell| {
                let center = shell.center();
                atoms
                    .iter()
                    .position(|&r| r == center)
                    .ok_or(IntegralError::ChargeNotOnAtom { center })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rows = pair_rows(self, &[], 15, None, |_, pair, a, b, out| {
            let qa = [(a, 1.0)];
            let qb = [(b, 1.0)];
            let field = std::array::from_fn::<_, 3, _>(|k| {
                Linear::about(
                    cross(axis(k), difference(pair.ket.center, origin)).map(|x| -0.5 * x),
                    pair.ket.center,
                )
                .times(&qb)
            });
            for k in 0..3 {
                out[k] = pair.contract(&qa, &field[k], 0);
            }
            for axis in 0..3 {
                let da = derivative(&[(a, -1.0)], pair.bra.exp, axis);
                out[3 + 4 * axis] = pair.contract(&da, &qb, 0);
                for k in 0..3 {
                    out[4 + 4 * axis + k] = pair.contract(&da, &field[k], 0);
                }
            }
        });
        let mut rows = rows.into_iter();
        let field_ket = std::array::from_fn(|_| rows.next().unwrap());
        let n = self.nao();
        let mut atom_rows = vec![Vec::new(); atoms.len()];
        for ((&atom, shell), offset) in owners.iter().zip(self.shells()).zip(self.offsets()) {
            atom_rows[atom].extend(offset..offset + shell.n_func());
        }
        let packed: Vec<_> = rows.collect();
        let mut nuclear_bra = Vec::with_capacity(3 * atoms.len());
        let mut mixed = Vec::with_capacity(3 * atoms.len());
        for indices in &atom_rows {
            let select = |m: &Matrix| {
                indices
                    .iter()
                    .flat_map(|&i| m[i * n..(i + 1) * n].iter().copied())
                    .collect::<Vec<_>>()
            };
            for axis in 0..3 {
                nuclear_bra.push(select(&packed[4 * axis]));
                mixed.push(std::array::from_fn(|k| select(&packed[4 * axis + 1 + k])));
            }
        }
        Ok(LondonConnection {
            atom_rows,
            nuclear_bra,
            field_ket,
            mixed,
        })
    }
}
