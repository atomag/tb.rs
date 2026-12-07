//! Local Taylor coefficients for well-separated target cells.
use super::{expansion, hermite_count, hermite_idx, HarmonicMoments};
use std::sync::OnceLock;

const ORDER: usize = 6;
const SOURCE_ORDER: usize = 4;
const LOCAL_SIZE: usize = hermite_count(ORDER);
const SIZE: usize = hermite_count(ORDER + SOURCE_ORDER);

pub(super) struct Local {
    center: [f64; 3],
    radius: f64,
    budget: f64,
    sum: [f64; LOCAL_SIZE],
    active: bool,
}

struct Layout {
    powers: Vec<[usize; 3]>,
    // Zero denotes a missing predecessor. The first real coefficient starts at one.
    parents: Vec<[[usize; 2]; 3]>,
    shifts: Vec<Vec<(usize, f64)>>,
}

fn layout() -> &'static Layout {
    static PLAN: OnceLock<Layout> = OnceLock::new();
    PLAN.get_or_init(|| {
        let mut powers = vec![[0; 3]; SIZE];
        let mut parents = vec![[[0; 2]; 3]; SIZE];
        for l in 0..=ORDER + SOURCE_ORDER {
            for x in 0..=l {
                for y in 0..=l - x {
                    let z = l - x - y;
                    let i = hermite_idx(x, y, z);
                    powers[i] = [x, y, z];
                    for k in 0..3 {
                        let mut a = powers[i];
                        for j in 0..a[k].min(2) {
                            a[k] -= 1;
                            parents[i][k][j] = 1 + hermite_idx(a[0], a[1], a[2]);
                        }
                    }
                }
            }
        }
        let shifts = powers[..hermite_count(SOURCE_ORDER)]
            .iter()
            .map(|a| {
                powers[..LOCAL_SIZE]
                    .iter()
                    .map(|b| {
                        let mut f = if b.iter().sum::<usize>() % 2 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        for k in 0..3 {
                            for j in 1..=a[k] {
                                f *= (b[k] + j) as f64;
                            }
                        }
                        (1 + hermite_idx(a[0] + b[0], a[1] + b[1], a[2] + b[2]), f)
                    })
                    .collect()
            })
            .collect();
        Layout {
            powers,
            parents,
            shifts,
        }
    })
}

impl Local {
    pub(super) fn new(low: [f64; 3], high: [f64; 3], budget: f64) -> Self {
        let center = std::array::from_fn(|k| 0.5 * low[k] + 0.5 * high[k]);
        let radius = (0..3)
            .map(|k| {
                (high[k] - center[k])
                    .abs()
                    .max((center[k] - low[k]).abs())
                    .powi(2)
            })
            .sum::<f64>()
            .sqrt();
        Self {
            center,
            radius,
            budget,
            sum: [0.; LOCAL_SIZE],
            active: false,
        }
    }

    pub(super) fn add(&mut self, source: [f64; 3], h: &HarmonicMoments) -> bool {
        if h.order > SOURCE_ORDER || self.radius == 0.0 {
            return false;
        }
        let q: [f64; 3] = std::array::from_fn(|k| source[k] - self.center[k]);
        let rr = q.iter().map(|x| x * x).sum::<f64>();
        let distance = rr.sqrt();
        let d = distance - self.radius;
        if d <= self.radius || !rr.is_finite() {
            return false;
        }
        let n = ORDER + 1;
        let mut scale = (self.radius / d).powi(n as i32) / d;
        let mut bound = 0.0;
        for (l, &norm) in h.norms.iter().enumerate() {
            if norm > 0.0 && !scale.is_normal() {
                return false;
            }
            bound += scale * norm;
            scale *= (n + l + 1) as f64 / d;
        }
        if !(bound < self.budget) {
            return false;
        }
        let plan = layout();
        // Form derivatives at unit separation. Local coordinates use the
        // tile radius, so their monomials have magnitude at most one.
        let unit = q.map(|v| v / distance);
        let mut powers = [1.; ORDER + 1];
        for n in 1..=ORDER {
            powers[n] = powers[n - 1] * (self.radius / distance);
        }
        let mut coeff = [0.; SIZE + 1];
        coeff[1] = 1.0;
        for l in 1..=ORDER + h.order {
            let inv = -1.0 / l as f64;
            let c1 = (2 * l - 1) as f64 * inv;
            let c2 = (l - 1) as f64 * inv;
            for i in hermite_count(l - 1)..hermite_count(l) {
                let [x, y, z] = plan.parents[i];
                coeff[i + 1] = c1
                    * (unit[0] * coeff[x[0]] + unit[1] * coeff[y[0]] + unit[2] * coeff[z[0]])
                    + c2 * (coeff[x[1]] + coeff[y[1]] + coeff[z[1]]);
            }
        }
        let mut next = self.sum;
        expansion::coefficients(h, |a, weight| {
            if weight != 0.0 {
                let scaled = (0..=a.iter().sum::<usize>()).fold(weight, |w, _| w / distance);
                let shifts = &plan.shifts[hermite_idx(a[0], a[1], a[2])];
                for ((out, &(i, f)), b) in next.iter_mut().zip(shifts).zip(&plan.powers) {
                    *out += scaled * (f * coeff[i] * powers[b.iter().sum::<usize>()]);
                }
            }
        });
        if !next.iter().map(|v| v.abs()).sum::<f64>().is_finite() {
            return false;
        }
        self.sum = next;
        self.active = true;
        true
    }

    pub(super) fn value(&self, point: [f64; 3]) -> f64 {
        if !self.active {
            return 0.0;
        }
        let v: [[f64; ORDER + 1]; 3] = std::array::from_fn(|k| {
            let mut a = [1.; ORDER + 1];
            for i in 1..=ORDER {
                a[i] = a[i - 1] * ((point[k] - self.center[k]) / self.radius);
            }
            a
        });
        self.sum
            .iter()
            .zip(&layout().powers)
            .map(|(w, &[x, y, z])| w * v[0][x] * v[1][y] * v[2][z])
            .sum()
    }
}
