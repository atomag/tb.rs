use super::{transform_for, EriBuilder, IntegralPlan, Matrices, PackedDensity, QuartetScratch};
use std::simd::{f64x4, num::SimdFloat, StdFloat};

#[derive(Debug)]
pub(super) struct Layout {
    widths: Vec<usize>,
    offsets: Vec<usize>,
    nao: usize,
    transforms: Vec<Option<usize>>,
    transposes: Vec<Vec<f64>>,
}

impl Layout {
    pub(super) fn new(builder: &EriBuilder<'_>) -> Self {
        let widths: Vec<_> = builder.shells.iter().map(|shell| shell.n_cart()).collect();
        let mut nao = 0;
        let offsets = widths
            .iter()
            .map(|&width| {
                let offset = nao;
                nao += width;
                offset
            })
            .collect();
        let mut transposes = vec![Vec::new(); crate::engine::os::MAX_L + 1];
        let transforms = widths
            .iter()
            .enumerate()
            .map(|(i, &width)| {
                transform_for(builder, i).map(|values| {
                    let l = builder.shells[i].l();
                    if transposes[l].is_empty() {
                        let rows = values.len() / width;
                        transposes[l] = (0..width)
                            .flat_map(|a| (0..rows).map(move |i| values[i * width + a]))
                            .collect();
                    }
                    l
                })
            })
            .collect();
        Self {
            widths,
            offsets,
            nao,
            transforms,
            transposes,
        }
    }

    pub(super) fn size(&self) -> usize {
        self.nao * self.nao
    }

    fn offset(&self, i: usize, j: usize) -> usize {
        self.offsets[i] * self.nao + self.widths[i] * self.offsets[j]
    }

    fn pairs(plan: &IntegralPlan, symmetric: bool) -> impl Iterator<Item = (usize, usize)> + '_ {
        plan.pairs.iter().flat_map(move |&(i, j)| {
            std::iter::once((i, j)).chain((i != j && !symmetric).then_some((j, i)))
        })
    }

    pub(super) fn pack(&self, plan: &IntegralPlan, density: &[f64], symmetric: bool) -> Vec<f64> {
        let mut packed = vec![0.0; self.size()];
        let mut scratch = QuartetScratch::default();
        for (i, j) in Self::pairs(plan, symmetric) {
            let [ni, nj] = [plan.nfunc[i], plan.nfunc[j]];
            scratch.block.clear();
            for a in plan.offs[i]..plan.offs[i] + ni {
                let start = a * plan.nao + plan.offs[j];
                if symmetric {
                    let transpose = plan.offs[j]..plan.offs[j] + nj;
                    scratch.block.extend(
                        density[start..start + nj]
                            .iter()
                            .zip(transpose)
                            .map(|(&ab, b)| ab.midpoint(density[b * plan.nao + a])),
                    );
                } else {
                    scratch.block.extend_from_slice(&density[start..start + nj]);
                }
            }
            let len = scratch.transform(
                [ni, nj, 1, 1],
                &[
                    self.transforms[i].map(|l| self.transposes[l].as_slice()),
                    self.transforms[j].map(|l| self.transposes[l].as_slice()),
                    None,
                    None,
                ],
            );
            let [ab, ba] = [self.offset(i, j), self.offset(j, i)];
            packed[ab..ab + len].copy_from_slice(&scratch.block[..len]);
            if !symmetric {
                continue;
            }
            let [na, nb] = [self.widths[i], self.widths[j]];
            if i == j {
                for a in 0..na {
                    for b in 0..a {
                        let lower = ab + a * nb + b;
                        let upper = ab + b * nb + a;
                        let value = packed[lower].midpoint(packed[upper]);
                        packed[lower] = value;
                        packed[upper] = value;
                    }
                }
            } else {
                for a in 0..na {
                    for b in 0..nb {
                        packed[ba + b * na + a] = scratch.block[a * nb + b];
                    }
                }
            }
        }
        packed
    }

    pub(super) fn unpack(&self, plan: &IntegralPlan, packed: &[f64], symmetric: bool) -> Vec<f64> {
        let mut output = vec![0.0; plan.nao * plan.nao];
        let mut scratch = QuartetScratch::default();
        for (i, j) in Self::pairs(plan, symmetric) {
            let [na, nb] = [self.widths[i], self.widths[j]];
            let [ab, ba] = [self.offset(i, j), self.offset(j, i)];
            scratch.block.clear();
            for a in 0..na {
                for b in 0..nb {
                    let lower = packed[ab + a * nb + b];
                    let value = if symmetric {
                        lower.midpoint(packed[ba + b * na + a])
                    } else {
                        lower
                    };
                    scratch.block.push(value);
                }
            }
            scratch.transform(
                [na, nb, 1, 1],
                &[plan.c2s[i].as_deref(), plan.c2s[j].as_deref(), None, None],
            );
            let [ni, nj] = [plan.nfunc[i], plan.nfunc[j]];
            for a in 0..ni {
                let count = if symmetric && i == j { a + 1 } else { nj };
                for b in 0..count {
                    let [row, col] = [plan.offs[i] + a, plan.offs[j] + b];
                    let value = scratch.block[a * nj + b];
                    output[row * plan.nao + col] = value;
                    if symmetric {
                        output[col * plan.nao + row] = value;
                    }
                }
            }
        }
        output
    }

    pub(super) fn widths(&self, shells: [usize; 4]) -> [usize; 4] {
        shells.map(|i| self.widths[i])
    }

    #[inline]
    pub(super) fn contract<const S: usize, const J: bool, const K: bool>(
        &self,
        shells: [usize; 4],
        [na, nb, nc, nd]: [usize; 4],
        block: &[f64],
        density: &PackedDensity<'_, S>,
        out: &mut Matrices<S>,
        symmetric: bool,
    ) {
        let [i, j, k, l] = shells;
        let ab = self.offset(i, j);
        let cd = self.offset(k, l);
        let ac = self.offset(i, k);
        let ad = self.offset(i, l);
        let bc = self.offset(j, k);
        let bd = self.offset(j, l);
        let ca = self.offset(k, i);
        let da = self.offset(l, i);
        let cb = self.offset(k, j);
        let db = self.offset(l, j);
        // Repeated shells already occur in all AO orders in the raw block.
        let permutations = (1 + usize::from(i != j))
            * (1 + usize::from(k != l))
            * (1 + usize::from([i, j] != [k, l]));
        let j_weight = 0.5 * permutations as f64;
        let k_weight = if symmetric { 0.25 } else { 0.125 } * permutations as f64;
        if symmetric {
            let mut values = block.chunks_exact(nd);
            for a in 0..na {
                let ad = ad + a * nd;
                for b in 0..nb {
                    let ab = ab + a * nb + b;
                    let bd = bd + b * nd;
                    for c in 0..nc {
                        let row = values.next().unwrap();
                        if J {
                            let cd = cd + c * nd;
                            let update = contract_row(
                                row,
                                density.j[ab] * j_weight,
                                &density.j[cd..][..nd],
                                &mut out.j[cd..][..nd],
                            );
                            out.j[ab] += j_weight * update;
                        }
                        if K {
                            let ac = ac + a * nc + c;
                            let bc = bc + b * nc + c;
                            for (target, input) in out.k.iter_mut().zip(density.k) {
                                let update = contract_row(
                                    row,
                                    input[bc] * k_weight,
                                    &input[bd..][..nd],
                                    &mut target[ad..][..nd],
                                );
                                target[ac] += k_weight * update;
                                let update = contract_row(
                                    row,
                                    input[ac] * k_weight,
                                    &input[ad..][..nd],
                                    &mut target[bd..][..nd],
                                );
                                target[bc] += k_weight * update;
                            }
                        }
                    }
                }
            }
            return;
        }
        let mut values = block.iter();
        for a in 0..na {
            for b in 0..nb {
                let ab_row = ab + a * nb + b;
                for c in 0..nc {
                    let ac_row = ac + a * nc + c;
                    let bc_row = bc + b * nc + c;
                    for d in 0..nd {
                        let value = *values.next().unwrap();
                        if J {
                            let cd_row = cd + c * nd + d;
                            let value = j_weight * value;
                            out.j[ab_row] += value * density.j[cd_row];
                            out.j[cd_row] += value * density.j[ab_row];
                        }
                        if K {
                            let ad_row = ad + a * nd + d;
                            let bd_row = bd + b * nd + d;
                            let value = k_weight * value;
                            for (target, input) in out.k.iter_mut().zip(&density.k) {
                                target[ac_row] += value * input[bd_row];
                                target[ad_row] += value * input[bc_row];
                                target[bc_row] += value * input[ad_row];
                                target[bd_row] += value * input[ac_row];
                                let ca_row = ca + c * na + a;
                                let da_row = da + d * na + a;
                                let cb_row = cb + c * nb + b;
                                let db_row = db + d * nb + b;
                                target[ca_row] += value * input[db_row];
                                target[da_row] += value * input[cb_row];
                                target[cb_row] += value * input[da_row];
                                target[db_row] += value * input[ca_row];
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn contract_row(values: &[f64], scale: f64, density: &[f64], target: &mut [f64]) -> f64 {
    let (values, tail) = values.as_chunks::<4>();
    let (density, tail_density) = density.as_chunks::<4>();
    let (target, tail_target) = target.as_chunks_mut::<4>();
    let mut dot = f64x4::splat(0.0);
    for ((&values, &density), target) in values.iter().zip(density).zip(target) {
        let values = f64x4::from_array(values);
        dot = values.mul_add(f64x4::from_array(density), dot);
        *target = values
            .mul_add(f64x4::splat(scale), f64x4::from_array(*target))
            .to_array();
    }
    let mut dot = dot.reduce_sum();
    for ((&value, &density), target) in tail.iter().zip(tail_density).zip(tail_target) {
        dot = value.mul_add(density, dot);
        *target = value.mul_add(scale, *target);
    }
    dot
}
