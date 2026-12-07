//! Real regular solid harmonics for translated grid multipoles.
use super::{tri_idx, HarmonicMoments};
use crate::math::solid_harmonics::racah_real_solid_harmonic_coeff;
use std::sync::OnceLock;

const LIMIT: usize = super::MAX_PAIR_ORDER;
struct Degree {
    transform: Vec<Vec<(usize, usize, f64)>>,
    recurrence: Vec<(f64, f64)>,
}

fn degree(l: usize) -> &'static Degree {
    static DEGREES: [OnceLock<Degree>; LIMIT + 1] = [const { OnceLock::new() }; LIMIT + 1];
    DEGREES[l].get_or_init(|| {
        let factorial = |n: usize| (1..=n).fold(1., |v, i| v * i as f64);
        let transform = (-(l as i64)..=l as i64)
            .map(|m| {
                let mut row = Vec::new();
                for z in 0..=l.min(1) {
                    for y in 0..=l - z {
                        let x = l - y - z;
                        let w = racah_real_solid_harmonic_coeff(l, m, x, y, z)
                            * factorial(x)
                            * factorial(y)
                            * factorial(z);
                        if w != 0. {
                            row.push((z, tri_idx(x, y), w));
                        }
                    }
                }
                row
            })
            .collect();
        let recurrence = (0..=l)
            .map(|m| {
                if l == m {
                    return (0., 0.);
                }
                let d = ((l * l - m * m) as f64).sqrt();
                (
                    ((2 * l - 1) as f64) / d,
                    (((l - 1) * (l - 1)).saturating_sub(m * m) as f64).sqrt() / d,
                )
            })
            .collect();
        Degree {
            transform,
            recurrence,
        }
    })
}

#[derive(Debug)]
pub(super) struct Solid {
    // For each azimuthal order, consecutive degrees share the same azimuth.
    rows: Box<[[f64; 4]]>,
    order: usize,
}

impl Solid {
    pub(super) fn from_harmonic(h: &HarmonicMoments) -> Option<Self> {
        let mut rows = Vec::with_capacity((h.order + 1) * (h.order + 2) / 2);
        for m in 0..=h.order {
            for l in m..=h.order {
                let d = degree(l);
                let project = |index: usize| {
                    d.transform[index]
                        .iter()
                        .map(|&(z, i, w)| w * if z == 0 { h.h0[i] } else { h.h1[i] })
                        .sum::<f64>()
                };
                let (a, b) = d.recurrence[m];
                let scale = if m == 0 {
                    1.0
                } else {
                    std::f64::consts::SQRT_2
                };
                rows.push([
                    scale * project(l + m),
                    if m == 0 { 0. } else { scale * project(l - m) },
                    a,
                    b,
                ]);
            }
        }
        if rows.iter().flatten().any(|v| !v.is_finite()) {
            return None;
        }
        Some(Self {
            rows: rows.into_boxed_slice(),
            order: h.order,
        })
    }
    pub(super) fn bytes(&self) -> usize {
        size_of_val(self.rows.as_ref())
    }

    pub(super) fn packet(&self, q: &[[f64; 4]; 3], rr: [f64; 4]) -> [f64; 4] {
        let inv = rr.map(|x| x.sqrt().recip());
        let r2 = inv.map(|x| x * x);
        let [x, y, z] = q.map(|axis| std::array::from_fn::<_, 4, _>(|k| -axis[k] * r2[k]));
        let (mut re, mut im) = ([1.; 4], [0.; 4]);
        let mut sum = [0.; 4];
        let mut start = 0;
        for m in 0..=self.order {
            let rows = &self.rows[start..start + self.order + 1 - m];
            let mut v = [1.; 4];
            let mut prev = [0.; 4];
            let mut even = [rows[0][0]; 4];
            let mut odd = [rows[0][1]; 4];
            for &[c, s, a, b] in &rows[1..] {
                for k in 0..4 {
                    let next = a * z[k] * v[k] - b * r2[k] * prev[k];
                    prev[k] = v[k];
                    v[k] = next;
                    even[k] += c * next;
                    odd[k] += s * next;
                }
            }
            let step = (((2 * m + 1) as f64) / ((2 * m + 2) as f64)).sqrt();
            for k in 0..4 {
                sum[k] += even[k] * re[k] + odd[k] * im[k];
                let next = (x[k] * re[k] - y[k] * im[k]) * step;
                im[k] = (x[k] * im[k] + y[k] * re[k]) * step;
                re[k] = next;
            }
            start += rows.len();
        }
        std::array::from_fn(|k| sum[k] * inv[k])
    }
}
