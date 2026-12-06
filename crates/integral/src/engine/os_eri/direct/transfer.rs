//! The HGP transfer in factored shell-pair form.

use crate::engine::os_eri::{addr, n_addr};
use crate::math::am::{cart_components_ref, n_cart};
use std::simd::{f64x4, StdFloat};

#[derive(Debug)]
pub(crate) struct Transfer {
    ends: Vec<usize>,
    terms: Vec<(usize, f64)>,
    pub(crate) degree: usize,
}

impl Transfer {
    pub(crate) fn new(a: usize, b: usize, shift: [f64; 3]) -> Self {
        let mut ends = Vec::with_capacity(n_cart(a) * n_cart(b) + 1);
        let mut terms = Vec::new();
        ends.push(0);
        // Expand b about A. The three axes factor, including zero shifts.
        let axis = |power: usize, shift: f64| {
            (0..=power).map(move |r| {
                let k = r.min(power - r);
                let choose = (0..k).fold(1.0, |v, i| v * (power - i) as f64 / (i + 1) as f64);
                (r, choose * shift.powi((power - r) as i32))
            })
        };
        for &left in cart_components_ref(a) {
            for [bx, by, bz] in cart_components_ref(b).iter().copied() {
                for (x, cx) in axis(bx, shift[0]).filter(|(_, c)| *c != 0.0) {
                    for (y, cy) in axis(by, shift[1]).filter(|(_, c)| *c != 0.0) {
                        for (z, cz) in axis(bz, shift[2]).filter(|(_, c)| *c != 0.0) {
                            terms.push((
                                addr([left[0] + x, left[1] + y, left[2] + z]),
                                cx * cy * cz,
                            ));
                        }
                    }
                }
                ends.push(terms.len());
            }
        }
        Self {
            ends,
            terms,
            degree: a + b,
        }
    }

    fn rows(&self) -> impl Iterator<Item = &[(usize, f64)]> {
        self.ends
            .windows(2)
            .map(|ends| &self.terms[ends[0]..ends[1]])
    }

    #[inline(always)]
    fn row(&self, i: usize) -> &[(usize, f64)] {
        &self.terms[self.ends[i]..self.ends[i + 1]]
    }

    #[inline]
    pub(crate) fn apply_low<
        const F: usize,
        const CART_F: usize,
        const MID: usize,
        const OUT: usize,
        const KET_HRR: bool,
    >(
        &self,
        ket: &Self,
        class: &[f64],
        [a, c]: [usize; 2],
    ) -> [f64; OUT] {
        let mid: [f64; MID] = std::array::from_fn(|i| {
            let terms = self.row(i / F);
            dot(terms, |e| class[(e - a) * F + i % F])
        });
        let rows = if MID == 0 { class } else { &mid };
        std::array::from_fn(|i| {
            if KET_HRR {
                let start = i / CART_F * F;
                dot(ket.row(i % CART_F), |f| rows[start + f - c])
            } else {
                rows[i]
            }
        })
    }

    pub(crate) fn apply(
        &self,
        ket: &Self,
        class: &[f64],
        work: &mut Vec<f64>,
        block: &mut Vec<f64>,
    ) {
        let n = n_addr(ket.degree);
        work.resize(n, 0.0);
        block.resize((self.ends.len() - 1) * (ket.ends.len() - 1), 0.0);
        let width = ket.ends.len() - 1;
        for (bra_terms, block) in self.rows().zip(block.chunks_exact_mut(width)) {
            let &(first, coefficient) = &bra_terms[0];
            let mut row = &class[first * n..][..n];
            if bra_terms.len() > 1 || coefficient != 1.0 {
                for (out, &input) in work.iter_mut().zip(row) {
                    *out = coefficient * input;
                }
                for &(e, coefficient) in &bra_terms[1..] {
                    let src = &class[e * n..][..n];
                    let scale = f64x4::splat(coefficient);
                    let (out, tail) = work.as_chunks_mut::<4>();
                    let (input, rest) = src.as_chunks::<4>();
                    for (y, &x) in out.iter_mut().zip(input) {
                        *y = scale
                            .mul_add(f64x4::from_array(x), f64x4::from_array(*y))
                            .to_array();
                    }
                    for (y, &x) in tail.iter_mut().zip(rest) {
                        *y = coefficient.mul_add(x, *y);
                    }
                }
                row = work;
            }
            for (terms, out) in ket.rows().zip(block) {
                *out = dot(terms, |i| row[i]);
            }
        }
    }
}

#[inline(always)]
fn dot(terms: &[(usize, f64)], fetch: impl Fn(usize) -> f64) -> f64 {
    let (i, coefficient) = terms[0];
    let mut value = coefficient * fetch(i);
    for &(i, coefficient) in &terms[1..] {
        value = coefficient.mul_add(fetch(i), value);
    }
    value
}
