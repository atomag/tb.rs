//! Density-screened primitive packs for direct Hartree–Fock.

use super::{
    big4, big_sizes, boys_array4, ensure_len_v4, n_addr, vrr_small4, ClassAcc4, PrimPair,
    QuartetHeader4, ShellRef, V4,
};
use std::simd::{f64x4, num::SimdFloat, Select, StdFloat};

mod low;
pub(crate) use low::{direct_low, low_class};
mod transfer;
pub(crate) use transfer::Transfer;

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Product {
    pub(crate) center: [f64; 3],
    pub(crate) shift: [f64; 3],
    pub(crate) exponent: f64,
    pub(crate) half_inverse: f64,
    pub(crate) charge: f64,
    bound: f64,
}

#[derive(Debug, Default)]
pub(crate) struct DirectPairs {
    center: [Vec<f64>; 3],
    shift: [Vec<f64>; 3],
    exponent: Vec<f64>,
    half_inverse: Vec<f64>,
    charge: Vec<f64>,
    bounds: Vec<f64>,
    ends: Vec<usize>,
}

impl DirectPairs {
    pub(crate) fn push(
        &mut self,
        a: ShellRef<'_>,
        b: ShellRef<'_>,
        diagonal: bool,
        bound: impl Fn(f64, f64, f64, f64) -> f64,
    ) -> usize {
        let mut products = Vec::with_capacity(a.exps.len() * b.exps.len());
        let distance = super::dist2(a.center, b.center).sqrt();
        let delta = super::sub(b.center, a.center);
        for (i, (&alpha, &ca)) in a.exps.iter().zip(a.coeffs).enumerate() {
            for (j, (&beta, &cb)) in b.exps.iter().zip(b.coeffs).enumerate() {
                // Swapped primitives have the same product on a diagonal shell pair.
                if diagonal && i < j {
                    continue;
                }
                let exponent = alpha + beta;
                let fraction = beta / exponent;
                let overlap = (-(alpha * fraction) * distance * distance).exp();
                let multiplicity = if diagonal && i != j { 2.0 } else { 1.0 };
                let weight = overlap * ca * cb * multiplicity;
                if weight == 0.0 {
                    continue;
                }
                let shift = delta.map(|v| fraction * v);
                products.push(Product {
                    center: std::array::from_fn(|k| a.center[k] + shift[k]),
                    shift,
                    exponent,
                    half_inverse: 0.5 / exponent,
                    charge: weight / exponent,
                    bound: bound(
                        exponent,
                        fraction * distance,
                        alpha / exponent * distance,
                        weight,
                    ),
                });
            }
        }
        products.sort_unstable_by(|a, b| b.bound.total_cmp(&a.bound));
        for product in products {
            for axis in 0..3 {
                self.center[axis].push(product.center[axis]);
                self.shift[axis].push(product.shift[axis]);
            }
            self.exponent.push(product.exponent);
            self.half_inverse.push(product.half_inverse);
            self.charge.push(product.charge);
            self.bounds.push(product.bound);
        }
        let slot = self.ends.len();
        self.ends.push(self.bounds.len());
        slot
    }

    pub(crate) fn len(&self, slot: usize) -> usize {
        self.range(slot).len()
    }

    fn range(&self, slot: usize) -> std::ops::Range<usize> {
        let start = slot.checked_sub(1).map_or(0, |i| self.ends[i]);
        start..self.ends[slot]
    }

    fn product(&self, index: usize) -> Product {
        Product {
            center: std::array::from_fn(|i| self.center[i][index]),
            shift: std::array::from_fn(|i| self.shift[i][index]),
            exponent: self.exponent[index],
            half_inverse: self.half_inverse[index],
            charge: self.charge[index],
            bound: self.bounds[index],
        }
    }

    #[inline(always)]
    fn load(&self, lanes: [usize; 4]) -> ProductPack {
        let [a, b, c, d] = lanes;
        if a == d && a == b && a == c {
            self.load_with(|column| f64x4::splat(column[a]))
        } else if [b, c, d] == [a + 1, a + 2, a + 3] {
            self.load_with(|column| f64x4::from_slice(&column[a..]))
        } else {
            self.load_with(|column| f64x4::from_array(lanes.map(|i| column[i])))
        }
    }

    #[inline(always)]
    fn load_with(&self, load: impl Fn(&[f64]) -> f64x4) -> ProductPack {
        ProductPack {
            center: self.center.each_ref().map(|c| load(c)),
            shift: self.shift.each_ref().map(|c| load(c)),
            exponent: load(&self.exponent),
            half_inverse: load(&self.half_inverse),
            charge: load(&self.charge),
        }
    }
}

struct ProductPack {
    center: [f64x4; 3],
    shift: [f64x4; 3],
    exponent: f64x4,
    half_inverse: f64x4,
    charge: f64x4,
}

#[derive(Default)]
pub(crate) struct DirectBatch {
    class: [Vec<V4>; 4],
    work: Vec<V4>,
    offsets: Vec<usize>,
    slabs: Vec<usize>,
    rolling: Vec<super::Rolling4>,
    values: Vec<super::Rolling4>,
    rys: Option<Box<crate::engine::rys::RysTable>>,
}

struct Accumulator<'a> {
    class: &'a mut [Vec<V4>; 4],
    owners: [usize; 4],
}

impl ClassAcc4 for Accumulator<'_> {
    const FINAL_DEGREE_ONLY: bool = false;

    #[inline(always)]
    fn add(&mut self, _: [&PrimPair; 4], e: usize, f: usize, nf: usize, scale: V4, value: V4) {
        self.contract(e * nf + f, scale, value);
    }
}

impl Accumulator<'_> {
    #[inline(always)]
    fn contract(&mut self, index: usize, scale: V4, value: V4) {
        let [first, _, _, last] = self.owners;
        if first == last {
            let target = &mut self.class[first][index];
            *target = f64x4::from_array(scale)
                .mul_add(f64x4::from_array(value), f64x4::from_array(*target))
                .to_array();
        } else {
            for (lane, &owner) in self.owners.iter().enumerate() {
                let target = &mut self.class[owner][index][lane];
                *target = scale[lane].mul_add(value[lane], *target);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Job<'a> {
    pub(crate) bra: &'a Product,
    pub(crate) ket: &'a Product,
}

#[derive(Clone, Copy, Default)]
struct Pack {
    bra: [usize; 4],
    ket: [usize; 4],
    owners: [usize; 4],
    len: usize,
}

impl Pack {
    #[inline(always)]
    fn push(&mut self, p: usize, q: usize, owner: usize) {
        let lane = self.len;
        self.bra[lane] = p;
        self.ket[lane] = q;
        self.owners[lane] = owner;
        self.len += 1;
    }
}

#[inline]
fn packs(pairs: &DirectPairs, slots: &[([usize; 2], f64)], mut evaluate: impl FnMut(Pack)) {
    let mut batch = Pack::default();
    for (owner, &([a, b], cutoff)) in slots.iter().enumerate() {
        let bra = pairs.range(a);
        let ket = pairs.range(b);
        let largest = pairs.bounds[ket.start];
        let mut end = ket.end;
        for p in bra {
            let bound = pairs.bounds[p];
            if bound * largest < cutoff {
                break;
            }
            while end > ket.start && bound * pairs.bounds[end - 1] < cutoff {
                end -= 1;
            }
            let mut q = ket.start;
            if batch.len != 0 {
                let prefix = end.min(q + (4 - batch.len));
                for index in q..prefix {
                    batch.push(p, index, owner);
                }
                q = prefix;
                if batch.len == 4 {
                    evaluate(batch);
                    batch.len = 0;
                }
            }
            while end - q >= 4 {
                evaluate(Pack {
                    bra: [p; 4],
                    ket: [q, q + 1, q + 2, q + 3],
                    owners: [owner; 4],
                    len: 4,
                });
                q += 4;
            }
            for q in q..end {
                batch.push(p, q, owner);
            }
        }
    }
    if batch.len != 0 {
        let last = batch.len - 1;
        let [p, q, owner] = [batch.bra[last], batch.ket[last], batch.owners[last]];
        batch.bra[batch.len..].fill(p);
        batch.ket[batch.len..].fill(q);
        batch.owners[batch.len..].fill(owner);
        evaluate(batch);
    }
}

struct Geometry {
    pa: [V4; 3],
    qc: [V4; 3],
    half_p: V4,
    half_q: V4,
    header: QuartetHeader4,
}

#[inline(always)]
fn geometry(pairs: &DirectPairs, pack: Pack) -> Geometry {
    use std::simd::Mask;
    let bra = pairs.load(pack.bra);
    let ket = pairs.load(pack.ket);
    let p = bra.exponent;
    let q = ket.exponent;
    let inverse = f64x4::splat(1.0) / (p + q);
    let p_ratio = p * inverse;
    let q_ratio = q * inverse;
    let delta = std::array::from_fn(|i| bra.center[i] - ket.center[i]);
    let [x, y, z] = delta;
    let r2 = x.mul_add(x, y.mul_add(y, z * z));
    let charge = bra.charge * ket.charge;
    let active = Mask::<i64, 4>::from_array(std::array::from_fn(|i| i < pack.len));
    const TWO_PI_5_2: f64 = 34.986_836_655_249_725;
    Geometry {
        pa: bra.shift.map(f64x4::to_array),
        qc: ket.shift.map(f64x4::to_array),
        half_p: bra.half_inverse.to_array(),
        half_q: ket.half_inverse.to_array(),
        header: QuartetHeader4 {
            wp: delta.map(|r| (-q_ratio * r).to_array()),
            wq: delta.map(|r| (p_ratio * r).to_array()),
            pref: (f64x4::splat(TWO_PI_5_2) * inverse.sqrt()).to_array(),
            inv_2pq: (f64x4::splat(0.5) * inverse).to_array(),
            q_over_pq: q_ratio.to_array(),
            p_over_pq: p_ratio.to_array(),
            scale: active.select(charge, f64x4::splat(0.0)).to_array(),
            t: (p * q_ratio * r2).to_array(),
        },
    }
}

#[inline]
fn contract_packs<const M: usize>(
    class: &mut [Vec<V4>; 4],
    pairs: &DirectPairs,
    slots: &[([usize; 2], f64)],
    order: usize,
    mut evaluate: impl FnMut(Geometry, &[V4; M], &mut Accumulator<'_>),
) {
    let mut fm = [[0.0; 4]; M];
    let mut acc = Accumulator {
        class,
        owners: [0; 4],
    };
    packs(pairs, slots, |pack| {
        acc.owners = pack.owners;
        let geometry = geometry(pairs, pack);
        boys_array4(order, geometry.header.t, &mut fm[..=order]);
        evaluate(geometry, &fm, &mut acc);
    });
}

fn contract_small<const NE: usize, const NF: usize>(
    scratch: &mut DirectBatch,
    pairs: &DirectPairs,
    slots: &[([usize; 2], f64)],
) {
    let mut ea = [[0.0; 4]; 140];
    let mut eb1 = [[0.0; 4]; 360];
    let mut eb2 = [[0.0; 4]; 600];
    let mut eb3 = [[0.0; 4]; 800];
    let unused = PrimPair::default();
    contract_packs::<7>(
        &mut scratch.class,
        pairs,
        slots,
        NE + NF,
        |Geometry {
             pa,
             qc,
             half_p,
             half_q,
             header,
         },
         fm,
         acc| {
            if NE + NF == 0 {
                acc.contract(0, header.scale, super::v4_mul(header.pref, fm[0]));
            } else {
                vrr_small4::<NE, NF, _>(
                    [&unused; 4],
                    &pa,
                    &qc,
                    half_p,
                    half_q,
                    &header,
                    fm,
                    &mut ea,
                    &mut eb1,
                    &mut eb2,
                    &mut eb3,
                    acc,
                );
            }
        },
    );
}

fn contract_big<const NE: usize, const NF: usize>(
    scratch: &mut DirectBatch,
    pairs: &DirectPairs,
    slots: &[([usize; 2], f64)],
) {
    let work = &mut scratch.work;
    ensure_len_v4(work, big_sizes::<NE, NF>().1);
    let unused = PrimPair::default();
    contract_packs::<13>(
        &mut scratch.class,
        pairs,
        slots,
        NE + NF,
        |Geometry {
             pa,
             qc,
             half_p,
             half_q,
             header,
         },
         fm,
         acc| {
            big4::vrr_big4::<NE, NF>(&pa, &qc, half_p, half_q, &header, fm, work);
            big4::extract_vrr_big4::<NE, NF, _>([&unused; 4], header.scale, work, acc);
        },
    );
}

fn high_degree(
    scratch: &mut DirectBatch,
    pairs: &DirectPairs,
    slots: &[([usize; 2], f64)],
    [ne, nf]: [usize; 2],
) {
    use super::{cart_table, rolling_offsets, rolling_vrr, Rolling4};
    let level = rolling_offsets(ne, nf, &mut scratch.offsets, &mut scratch.slabs);
    scratch.rolling.resize(3 * level, Rolling4::default());
    scratch
        .values
        .resize(n_addr(ne) * n_addr(nf), Rolling4::default());
    let work = &mut scratch.rolling;
    let values = &mut scratch.values;
    let mut fm = [[0.0; 4]; 4 * super::MAX_L + 1];
    let mut acc = Accumulator {
        class: &mut scratch.class,
        owners: [0; 4],
    };
    packs(pairs, slots, |pack| {
        acc.owners = pack.owners;
        let Geometry {
            pa,
            qc,
            half_p,
            half_q,
            header,
        } = geometry(pairs, pack);
        let order = ne + nf;
        boys_array4(order, header.t, &mut fm[..=order]);
        for (value, &f) in work.iter_mut().zip(&fm[..=order]) {
            *value = Rolling4(super::v4_mul(header.pref, f));
        }
        values.fill(Rolling4::default());
        rolling_vrr(
            pa.map(Rolling4),
            qc.map(Rolling4),
            header.wp.map(Rolling4),
            header.wq.map(Rolling4),
            Rolling4(half_p),
            Rolling4(half_q),
            Rolling4(header.inv_2pq),
            Rolling4(header.q_over_pq),
            Rolling4(header.p_over_pq),
            ne,
            nf,
            level,
            &scratch.offsets,
            &scratch.slabs,
            cart_table(),
            work,
            Rolling4([1.0; 4]),
            values,
        );
        for (i, value) in values.iter().enumerate() {
            acc.contract(i, header.scale, value.0);
        }
    });
}

fn contract_rys(
    scratch: &mut DirectBatch,
    pairs: &DirectPairs,
    slots: &[([usize; 2], f64)],
    degrees: [usize; 2],
) {
    let cart = super::cart_table();
    let table = scratch.rys.get_or_insert_with(Box::default);
    let mut acc = Accumulator {
        class: &mut scratch.class,
        owners: [0; 4],
    };
    packs(pairs, slots, |pack| {
        acc.owners = pack.owners;
        let bra = pack.bra.map(|i| pairs.product(i));
        let ket = pack.ket.map(|i| pairs.product(i));
        let jobs = std::array::from_fn(|i| Job {
            bra: &bra[i],
            ket: &ket[i],
        });
        crate::engine::rys::class_pack(table, jobs, pack.len, degrees, cart, |index, value| {
            acc.contract(index, [1.0; 4], value);
        });
    });
}

/// Contract up to four shell quartets with the same cumulative angular degrees.
pub(crate) fn direct_batch(
    scratch: &mut DirectBatch,
    pairs: &DirectPairs,
    slots: &[([usize; 2], f64)],
    [ne, nf]: [usize; 2],
    rys: bool,
    output: &mut [Vec<f64>; 4],
) {
    let width = n_addr(ne) * n_addr(nf);
    for class in &mut scratch.class[..slots.len()] {
        ensure_len_v4(class, width);
        class[..width].fill([0.0; 4]);
    }
    macro_rules! row {
        ($e:expr, $low:ident) => {
            match nf {
                0 => $low::<$e, 0>(scratch, pairs, slots),
                1 => $low::<$e, 1>(scratch, pairs, slots),
                2 => $low::<$e, 2>(scratch, pairs, slots),
                3 => $low::<$e, 3>(scratch, pairs, slots),
                4 => contract_big::<$e, 4>(scratch, pairs, slots),
                5 => contract_big::<$e, 5>(scratch, pairs, slots),
                6 => contract_big::<$e, 6>(scratch, pairs, slots),
                _ => high_degree(scratch, pairs, slots, [ne, nf]),
            }
        };
    }
    if rys {
        contract_rys(scratch, pairs, slots, [ne, nf]);
    } else {
        match ne {
            0 => row!(0, contract_small),
            1 => row!(1, contract_small),
            2 => row!(2, contract_small),
            3 => row!(3, contract_small),
            4 => row!(4, contract_big),
            5 => row!(5, contract_big),
            6 => row!(6, contract_big),
            _ => high_degree(scratch, pairs, slots, [ne, nf]),
        }
    }
    for (target, class) in output.iter_mut().zip(&scratch.class).take(slots.len()) {
        target.resize(width, 0.0);
        for (value, &lanes) in target.iter_mut().zip(class) {
            *value = f64x4::from_array(lanes).reduce_sum();
        }
    }
}
