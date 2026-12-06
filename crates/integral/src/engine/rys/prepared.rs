//! Exchange-only prepared Rys path. The original primitive entry remains an oracle.
use super::*;

/// Gaussian products are independent of the other pair and of the ERI kernel.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PreparedPair {
    la: usize,
    lb: usize,
    exponent: f64,
    center: Vec3,
    shift: Vec3,
    separation: Vec3,
    weight: f64,
}
impl PreparedPair {
    pub(crate) fn new(a: Prim, b: Prim, coefficient: f64) -> Self {
        let exponent = a.exp + b.exp;
        let center = combine(a.exp, a.center, b.exp, b.center, exponent);
        let overlap = (-(a.exp * b.exp / exponent) * dist2(a.center, b.center)).exp();
        Self {
            la: a.l,
            lb: b.l,
            exponent,
            center,
            shift: sub(center, a.center),
            separation: sub(a.center, b.center),
            weight: coefficient * overlap,
        }
    }
    pub(crate) fn is_zero(&self) -> bool {
        self.weight == 0.0
    }
}

/// Exact Rys attenuation. No primitive cutoff beyond exact floating-point zero.
pub(crate) fn pair_into(a: &PreparedPair, b: &PreparedPair, omega: Option<f64>, out: &mut [f64]) {
    let maximum = a.la.max(a.lb).max(b.la).max(b.lb);
    match maximum {
        0 => evaluate::<1, 1>(a, b, omega, out),
        1 => evaluate::<2, 3>(a, b, omega, out),
        2 => evaluate::<3, 5>(a, b, omega, out),
        3 => evaluate::<4, 7>(a, b, omega, out),
        _ => evaluate::<L1, LT1>(a, b, omega, out),
    }
}

fn evaluate<const L: usize, const T: usize>(
    a: &PreparedPair,
    b: &PreparedPair,
    omega: Option<f64>,
    out: &mut [f64],
) {
    let (la, lb, lc, ld) = (a.la, a.lb, b.la, b.lb);
    let (p, q) = (a.exponent, b.exponent);
    let pq = p + q;
    let rho = p * q / pq;
    let pq_vec = sub(a.center, b.center);
    let argument = rho * norm2(pq_vec);
    let nroots = (la + lb + lc + ld) / 2 + 1;
    let mut roots = [0.0; MAX_RYS_ROOTS];
    let mut weights = [0.0; MAX_RYS_ROOTS];
    let attenuation = omega.map_or(1.0, |w| w * w / (rho + w * w));
    rys_roots_weights(nroots, attenuation * argument, &mut roots, &mut weights);
    use std::f64::consts::PI;
    let prefactor =
        2.0 * PI * PI * PI.sqrt() / (p * q * pq.sqrt()) * a.weight * b.weight * attenuation.sqrt();
    if la + lb + lc + ld == 0 {
        out[0] += prefactor * weights[0];
        return;
    }
    let mut ix = [[[[0.0; L]; L]; L]; L];
    let mut iy = ix;
    let mut iz = ix;
    let nb = n_cart(lb);
    let nc = n_cart(lc);
    let nd = n_cart(ld);
    for root in 0..nroots {
        let x = attenuation * roots[root];
        let b00 = x / (2.0 * pq);
        let b10 = (1.0 - x * q / pq) / (2.0 * p);
        let b01 = (1.0 - x * p / pq) / (2.0 * q);
        let cq = x * q / pq;
        let cp = x * p / pq;
        for (axis, target) in [&mut ix, &mut iy, &mut iz].into_iter().enumerate() {
            axis_table::<L, T>(
                [la, lb, lc, ld],
                a.shift[axis] - cq * pq_vec[axis],
                b.shift[axis] + cp * pq_vec[axis],
                b10,
                b01,
                b00,
                a.separation[axis],
                b.separation[axis],
                target,
            );
        }
        let scale = prefactor * weights[root];
        for (i, ai) in cart_components(la).iter().enumerate() {
            for (j, aj) in cart_components(lb).iter().enumerate() {
                for (k, ak) in cart_components(lc).iter().enumerate() {
                    for (l, al) in cart_components(ld).iter().enumerate() {
                        out[((i * nb + j) * nc + k) * nd + l] += scale
                            * ix[ai[0]][aj[0]][ak[0]][al[0]]
                            * iy[ai[1]][aj[1]][ak[1]][al[1]]
                            * iz[ai[2]][aj[2]][ak[2]][al[2]];
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn axis_table<const L: usize, const T: usize>(
    ls: [usize; 4],
    c00: f64,
    cp0: f64,
    b10: f64,
    b01: f64,
    b00: f64,
    ab: f64,
    cd: f64,
    out: &mut [[[[f64; L]; L]; L]; L],
) {
    let [la, lb, lc, ld] = ls;
    let na = la + lb;
    let nk = lc + ld;
    let mut g = [[0.0; T]; T];
    g[0][0] = 1.0;
    if na > 0 {
        g[1][0] = c00;
    }
    for n in 1..na {
        g[n + 1][0] = c00 * g[n][0] + n as f64 * b10 * g[n - 1][0];
    }
    for m in 0..nk {
        for n in 0..=na {
            let mut v = cp0 * g[n][m];
            if m > 0 {
                v += m as f64 * b01 * g[n][m - 1];
            }
            if n > 0 {
                v += n as f64 * b00 * g[n - 1][m];
            }
            g[n][m + 1] = v;
        }
    }
    let mut h = [[[0.0; T]; L]; T];
    for i in 0..=na {
        for m in 0..=nk {
            h[i][0][m] = g[i][m];
        }
    }
    for j in 1..=lb {
        for i in 0..=na - j {
            for m in 0..=nk {
                h[i][j][m] = h[i + 1][j - 1][m] + ab * h[i][j - 1][m];
            }
        }
    }
    for i in 0..=la {
        for j in 0..=lb {
            let mut t = [[0.0; L]; T];
            for k in 0..=nk {
                t[k][0] = h[i][j][k];
            }
            for l in 1..=ld {
                for k in 0..=nk - l {
                    t[k][l] = t[k + 1][l - 1] + cd * t[k][l - 1];
                }
            }
            for k in 0..=lc {
                for l in 0..=ld {
                    out[i][j][k][l] = t[k][l];
                }
            }
        }
    }
}
