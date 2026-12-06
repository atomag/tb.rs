use rayon::prelude::*;
use std::sync::Mutex;

use super::polynomial::{location, Linear, Power};
use super::{axis, check_degree, cross, difference};
use crate::engine::os_eri::{shell_pair_data, ShellPairData, ShellRef};
use crate::engine::rys;
use crate::integrals::{
    check_erf_omega, check_erfc_omega, contract_quartet_cached, effective_coeffs,
};
use crate::math::am::{cart_components, n_cart};
use crate::math::norm::cart_norm;
use crate::{Basis, Engine, EriKernel, IntegralError, Shell, ShellKind};

/// First field derivatives of the AO Fock operator and six field energy derivatives.
pub struct LondonContraction {
    pub first: [Vec<f64>; 3],
    pub energy: [f64; 6],
}

/// Gaussian product data shared by the orbital and density multipole transforms.
pub struct MagneticProduct {
    pub point: [f64; 4],
    pub pa: [f64; 3],
    pub pb: [f64; 3],
    pub coefficient: f64,
}

pub fn magnetic_products(a: &Shell, b: &Shell) -> Vec<MagneticProduct> {
    product_rows(
        a,
        b,
        a.exponents().iter().enumerate().flat_map(|(i, &alpha)| {
            b.exponents()
                .iter()
                .enumerate()
                .map(move |(j, &beta)| (alpha, beta, a.primitive_coeff(i) * b.primitive_coeff(j)))
        }),
    )
}

/// Bound the Coulomb potential of each primitive by a positive Gaussian.
/// The sum of the discarded bounds is at most 1e-14 per shell pair.
pub(super) fn cosx_primitives(a: &Shell, b: &Shell, phases: bool) -> Vec<(f64, f64, f64)> {
    let delta = difference(a.center(), b.center());
    let rr = delta.iter().map(|v| v * v).sum::<f64>();
    let norm = |s: &Shell| {
        crate::shell_transform_ref(s).map_or(1., |m| {
            m.chunks_exact(s.n_cart())
                .map(|r| r.iter().map(|x| x.abs()).sum::<f64>())
                .fold(0., f64::max)
        })
    };
    let distance = rr.sqrt();
    let degree = a.l() + b.l() + 2 * usize::from(phases);
    let offset = cross(delta, a.center())
        .into_iter()
        .map(f64::abs)
        .fold(0., f64::max);
    let scale = norm(a) * norm(b);
    let cutoff = 1e-14 / (a.n_prim() * b.n_prim()) as f64;
    let mut out = Vec::new();
    for (i, &alpha) in a.exponents().iter().enumerate() {
        for (j, &beta) in b.exponents().iter().enumerate() {
            let p = alpha + beta;
            let coeff = a.primitive_coeff(i) * b.primitive_coeff(j);
            // Each polynomial factor consumes an equal part of half the product Gaussian.
            // The other half integrates against 1/r to at most 4 pi / p.
            let radius = (degree as f64 / (std::f64::consts::E * p)).sqrt();
            let mut bound = scale
                * coeff.abs()
                * (distance * beta / p + radius).powi(a.l() as i32)
                * (distance * alpha / p + radius).powi(b.l() as i32)
                * (-alpha * beta * rr / p).exp()
                * 4.
                * std::f64::consts::PI
                / p;
            if phases {
                let q = 0.5 * (offset + distance * radius);
                bound *= q.max(1.).powi(2);
            }
            if bound >= cutoff {
                out.push((alpha, beta, coeff));
            }
        }
    }
    out
}

pub fn cosx_products(a: &Shell, b: &Shell, phases: bool) -> Vec<MagneticProduct> {
    product_rows(a, b, cosx_primitives(a, b, phases))
}

fn product_rows(
    a: &Shell,
    b: &Shell,
    primitives: impl IntoIterator<Item = (f64, f64, f64)>,
) -> Vec<MagneticProduct> {
    let delta = difference(b.center(), a.center());
    let rr = delta.iter().map(|v| v * v).sum::<f64>();
    let mut products = Vec::<MagneticProduct>::new();
    for (alpha, beta, weight) in primitives {
        let mass = alpha + beta;
        let coefficient = weight * (-alpha * beta * rr / mass).exp();
        if coefficient == 0. {
            continue;
        }
        if rr == 0. {
            // A common center makes equal exponent sums the same Gaussian.
            if let Some(prior) = products.iter_mut().find(|p| p.point[3] == mass) {
                prior.coefficient += coefficient;
                continue;
            }
        }
        let pa = delta.map(|v| v * beta / mass);
        let pb = delta.map(|v| -v * alpha / mass);
        let [x, y, z] = std::array::from_fn(|k| a.center()[k] + pa[k]);
        products.push(MagneticProduct {
            point: [x, y, z, mass],
            pa,
            pb,
            coefficient,
        });
    }
    products
}

impl LondonContraction {
    fn zero(n: usize) -> Self {
        Self {
            first: std::array::from_fn(|_| vec![0.0; n * n]),
            energy: [0.0; 6],
        }
    }
}

fn merge_rows(dest: &Mutex<Vec<[f64; 3]>>, rows: &[[f64; 3]]) {
    let mut dest = dest.lock().unwrap();
    for (a, b) in dest.iter_mut().zip(rows) {
        for k in 0..3 {
            a[k] += b[k];
        }
    }
}
impl Basis {
    /// Apply exchange to three skew AO densities. Reversing a quartet's pair order
    /// gives the opposite output triangle, so each unordered shell quartet suffices.
    pub fn skew_exchange(
        &self,
        d: &[[f64; 3]],
        kernels: &[(EriKernel, f64)],
        bounds: &[f64],
    ) -> Result<Vec<[f64; 3]>, IntegralError> {
        use crate::integrals::{
            quartet_into_scratch_erf, quartet_into_scratch_erfc, quartet_into_scratch_pairs,
            QuartetScratch,
        };
        let n = self.nao();
        let shells = self.shells();
        let offsets = self.offsets();
        if d.len() != n * n {
            return Err(IntegralError::GammaLengthMismatch {
                expected: n * n,
                got: d.len(),
            });
        }
        let ns = shells.len();
        let count = ns * (ns + 1) / 2;
        if bounds.len() != count {
            return Err(IntegralError::GammaLengthMismatch {
                expected: count,
                got: bounds.len(),
            });
        }
        let coeff: Vec<_> = shells.iter().map(effective_coeffs).collect();
        let transforms: Vec<_> = shells.iter().map(crate::shell_transform_ref).collect();
        let pairs: Vec<_> = (0..ns).flat_map(|i| (0..=i).map(move |j| (i, j))).collect();
        let products: Vec<_> = pairs
            .iter()
            .map(|&(i, j)| {
                shell_pair_data(
                    shell_ref(&shells[i], &coeff[i]),
                    shell_ref(&shells[j], &coeff[j]),
                )
            })
            .collect();
        let peak: Vec<_> = (0..ns * ns)
            .map(|x| {
                let (i, j) = (x / ns, x % ns);
                let mut max = 0.0_f64;
                for u in offsets[i]..offsets[i] + shells[i].n_func() {
                    let start = u * n + offsets[j];
                    for v in d[start..start + shells[j].n_func()].iter().flatten() {
                        max = max.max(v.abs());
                    }
                }
                max
            })
            .collect();
        let tol = 1e-14 / (n * n) as f64;
        let shared: Vec<_> = shells
            .iter()
            .map(|s| Mutex::new(vec![[0.; 3]; s.n_func() * n]))
            .collect();
        (0..count)
            .into_par_iter()
            .for_each_init(QuartetScratch::default, |scratch, p| {
                let (a, b) = pairs[p];
                let mut left = vec![[0.; 3]; n * shells[a].n_func()];
                let mut right = vec![[0.; 3]; n * shells[b].n_func()];
                for (q, &(c, e)) in pairs[..=p].iter().enumerate() {
                    let max = peak[a * ns + c]
                        .max(peak[a * ns + e])
                        .max(peak[b * ns + c])
                        .max(peak[b * ns + e]);
                    if max * bounds[p] * bounds[q] < tol {
                        continue;
                    }
                    let ids = [a, b, c, e];
                    let quartet = ids.map(|i| &shells[i]);
                    let eff = ids.map(|i| coeff[i].as_slice());
                    let mats = ids.map(|i| transforms[i]);
                    let dims = quartet.map(|s| s.n_func());
                    for &(kernel, weight) in kernels {
                        let len = match kernel {
                            EriKernel::Coulomb => quartet_into_scratch_pairs(
                                scratch,
                                Engine::Auto,
                                quartet,
                                eff,
                                mats,
                                &products[p],
                                &products[q],
                            ),
                            EriKernel::Erf { omega } => {
                                quartet_into_scratch_erf(scratch, quartet, eff, mats, omega)
                            }
                            EriKernel::Erfc { omega } => {
                                quartet_into_scratch_erfc(scratch, quartet, eff, mats, omega)
                            }
                        };
                        let scale = if p == q { 0.5 * weight } else { weight };
                        let mut vals = scratch.block[..len].iter();
                        for i in offsets[a]..offsets[a] + dims[0] {
                            for j in offsets[b]..offsets[b] + dims[1] {
                                for k in offsets[c]..offsets[c] + dims[2] {
                                    for l in offsets[e]..offsets[e] + dims[3] {
                                        let value = scale * vals.next().unwrap();
                                        let add = |row: &mut [f64; 3], v: [f64; 3]| {
                                            for t in 0..3 {
                                                row[t] += value * v[t];
                                            }
                                        };
                                        let u = (i - offsets[a]) * n;
                                        let v = (j - offsets[b]) * n;
                                        add(&mut left[u + k], d[j * n + l]);
                                        if a != b {
                                            add(&mut right[v + k], d[i * n + l]);
                                        }
                                        if c != e {
                                            add(&mut left[u + l], d[j * n + k]);
                                        }
                                        if a != b && c != e {
                                            add(&mut right[v + l], d[i * n + k]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                merge_rows(&shared[a], &left);
                if a != b {
                    merge_rows(&shared[b], &right);
                }
            });
        let mut out: Vec<_> = shared
            .into_iter()
            .flat_map(|s| s.into_inner().unwrap())
            .collect();
        for i in 0..n {
            out[i * n + i] = [0.; 3];
            for j in 0..i {
                out[i * n + j] = std::array::from_fn(|k| out[i * n + j][k] - out[j * n + i][k]);
                out[j * n + i] = out[i * n + j].map(|v| -v);
            }
        }
        Ok(out)
    }

    /// Signed Hermite multipoles of a symmetric AO density. Each record contains
    /// the Gaussian product center, exponent, and source multipoles in that order.
    pub fn density_multipoles(&self, density: &[f64]) -> Result<Vec<Vec<f64>>, IntegralError> {
        use crate::engine::md_eri::{hermite_components, PrimitiveEt};
        let n = self.nao();
        if density.len() != n * n {
            return Err(IntegralError::GammaLengthMismatch {
                expected: n * n,
                got: density.len(),
            });
        }
        let shells = self.shells();
        let offsets = self.offsets();
        let max = shells.iter().map(Shell::l).max().unwrap_or(0) * 2;
        let signs: Vec<_> = (0..=max)
            .map(|l| {
                hermite_components(l)
                    .into_iter()
                    .map(|p| {
                        if p.iter().sum::<usize>() % 2 == 0 {
                            1.
                        } else {
                            -1.
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let parts: Vec<_> = shells
            .par_iter()
            .enumerate()
            .map(|(i, a)| {
                let mut rows = vec![Vec::new(); max + 1];
                for (j, b) in shells[..=i].iter().enumerate() {
                    let cart =
                        super::shielding::cart_density(a, b, density, n, [offsets[i], offsets[j]]);
                    let order = a.l() + b.l();
                    let scale = if i == j { 1. } else { 2. };
                    for p in magnetic_products(a, b) {
                        let et = PrimitiveEt::from_product(
                            a.l(),
                            b.l(),
                            p.point[3],
                            p.pa,
                            p.pb,
                            p.coefficient,
                        );
                        let weights = et.forward(&cart);
                        if weights.iter().all(|&v| v == 0.) {
                            continue;
                        }
                        rows[order].extend(p.point);
                        rows[order].extend(
                            weights
                                .iter()
                                .zip(&signs[order])
                                .map(|(w, s)| w * s * scale),
                        );
                    }
                }
                rows
            })
            .collect();
        let mut rows = vec![Vec::new(); max + 1];
        for part in parts {
            for (dst, src) in rows.iter_mut().zip(part) {
                dst.extend(src);
            }
        }
        Ok(rows)
    }
    /// Collect three skew AO matrices and six energy derivatives from Cartesian
    /// shell blocks. The evaluator contracts all primitives before returning.
    pub fn london_from_blocks<E>(
        &self,
        density: &[f64],
        mut evaluate: impl FnMut(&[(usize, usize)]) -> Result<Vec<f64>, E>,
    ) -> Result<LondonContraction, E> {
        let n = self.nao();
        let offsets = self.offsets();
        let shells = self.shells();
        let mut groups = std::collections::BTreeMap::new();
        for (i, a) in shells.iter().enumerate() {
            for (j, b) in shells[..i]
                .iter()
                .enumerate()
                .filter(|(_, b)| a.center() != b.center())
            {
                groups
                    .entry((a.l(), b.l()))
                    .or_insert_with(Vec::new)
                    .push((i, j));
            }
        }
        let mut out = LondonContraction::zero(n);
        for pairs in groups.values() {
            for jobs in pairs.chunks(128) {
                let values = evaluate(jobs)?;
                let (a, b) = jobs[0];
                let len = shells[a].n_cart() * shells[b].n_cart() * 9;
                for (&(i, j), block) in jobs.iter().zip(values.chunks_exact(len)) {
                    let rows = std::array::from_fn(|t| {
                        crate::integrals::to_func_1e(
                            block.chunks_exact(9).map(|v| v[t]).collect(),
                            &shells[i],
                            &shells[j],
                        )
                    });
                    add_charge_rows(
                        &mut out,
                        &rows,
                        density,
                        n,
                        [offsets[i], offsets[j]],
                        shells[j].n_func(),
                    );
                }
            }
        }
        Ok(out)
    }
}

/// Cartesian coefficients of the three linear and six quadratic pair phases.
pub fn london_weights(a: &Shell, b: &Shell) -> Vec<f64> {
    let sizes = std::array::from_fn::<_, 3, _>(|d| n_cart(b.l() + d));
    let offsets = [0, sizes[0], sizes[0] + sizes[1]];
    let cols = 9 * b.n_cart();
    let mut out = vec![0.; sizes.iter().sum::<usize>() * cols];
    for (j, expansion) in pair_moments(a, b).into_iter().enumerate() {
        for (t, terms) in expansion.iter().enumerate() {
            for m in terms {
                out[(offsets[m.degree] + m.cart) * cols + 9 * j + t] += m.weight;
            }
        }
    }
    out
}

const AXES: [(usize, usize); 6] = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
const SHIFTS: [(usize, usize); 6] = [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)];

pub(super) fn raised(shell: &Shell, degree: usize) -> Shell {
    let l = shell.l() + degree;
    let coefficients = shell
        .exponents()
        .iter()
        .enumerate()
        .map(|(p, &alpha)| {
            let norm = if alpha == 0.0 {
                1.0
            } else {
                cart_norm(alpha, l, 0, 0)
            };
            shell.primitive_coeff(p) / norm
        })
        .collect();
    Shell::with_kind(
        l,
        shell.center(),
        shell.exponents().to_vec(),
        coefficients,
        ShellKind::Cartesian,
    )
    .expect("validated London shell")
}

fn eri_block(shells: [&Shell; 4], kernel: EriKernel) -> Vec<f64> {
    let [a, b, c, d] = shells;
    let [ea, eb, ec, ed] = shells.map(effective_coeffs);
    if matches!(kernel, EriKernel::Coulomb) {
        return contract_quartet_cached(Engine::Auto, a, &ea, b, &eb, c, &ec, d, &ed);
    }
    let mut block = vec![0.0; shells.iter().map(|s| s.n_cart()).product()];
    for (i, &ai) in ea.iter().enumerate() {
        for (j, &bj) in eb.iter().enumerate() {
            for (k, &ck) in ec.iter().enumerate() {
                for (l, &dl) in ed.iter().enumerate() {
                    let [a, b, c, d] = [a.prim(i), b.prim(j), c.prim(k), d.prim(l)];
                    let scale = ai * bj * ck * dl;
                    if let EriKernel::Erfc { .. } = kernel {
                        rys::coulomb_into(a, b, c, d, scale, &mut block);
                    }
                    let (omega, long_scale) = match kernel {
                        EriKernel::Erf { omega } => (omega, scale),
                        EriKernel::Erfc { omega } => (omega, -scale),
                        EriKernel::Coulomb => unreachable!(),
                    };
                    rys::erf_coulomb_into(a, b, c, d, omega, long_scale, &mut block);
                }
            }
        }
    }
    block
}

#[derive(Clone, Copy)]
struct Moment {
    degree: usize,
    cart: usize,
    weight: f64,
}
type Expansions = [Vec<Moment>; 9];

fn pair_moments(a: &Shell, b: &Shell) -> Vec<Expansions> {
    let phase = std::array::from_fn::<_, 3, _>(|k| {
        Linear::about(
            cross(axis(k), difference(a.center(), b.center())).map(|v| 0.5 * v),
            b.center(),
        )
    });
    cart_components(b.l())
        .into_iter()
        .map(|p| {
            let linear = phase.map(|q| q.times(&[(p, 1.0)]));
            std::array::from_fn(|axis| {
                let terms = if axis < 3 {
                    linear[axis].clone()
                } else {
                    let (k, l) = AXES[axis - 3];
                    phase[k].times(&linear[l])
                };
                let mut combined: Vec<Moment> = Vec::new();
                for (power, weight) in terms {
                    let (l, cart) = location(power);
                    let degree = l - b.l();
                    if let Some(term) = combined
                        .iter_mut()
                        .find(|t| t.degree == degree && t.cart == cart)
                    {
                        term.weight += weight;
                    } else {
                        combined.push(Moment {
                            degree,
                            cart,
                            weight,
                        });
                    }
                }
                combined
            })
        })
        .collect()
}

fn shell_ref<'a>(s: &'a Shell, coeff: &'a [f64]) -> ShellRef<'a> {
    ShellRef {
        l: s.l(),
        center: s.center(),
        exps: s.exponents(),
        coeffs: coeff,
    }
}

struct LondonPair<'a> {
    a: ShellRef<'a>,
    b: [ShellRef<'a>; 3],
    data: ShellPairData,
    moments: Vec<Expansions>,
}

fn quartet(
    shells: [&Shell; 4],
    b: &[Shell; 3],
    d: &[Shell; 3],
    left: &LondonPair<'_>,
    right: &LondonPair<'_>,
    kernel: EriKernel,
    mut contract: impl FnMut([usize; 4], [[f64; 9]; 2]),
) {
    let [a, b0, c, d0] = shells;
    let blocks = SHIFTS.map(|(i, j)| {
        if (i > 0 && a.center() == b0.center()) || (j > 0 && c.center() == d0.center()) {
            Vec::new()
        } else if matches!(kernel, EriKernel::Coulomb) {
            let mut block = vec![0.; a.n_cart() * b[i].n_cart() * c.n_cart() * d[j].n_cart()];
            crate::engine::os_eri::coulomb_shell_pairs_into(
                left.a,
                left.b[i],
                right.a,
                right.b[j],
                &left.data,
                &right.data,
                &mut block,
            );
            block
        } else {
            eri_block([a, &b[i], c, &d[j]], kernel)
        }
    });
    // Lookup indices for the six allowed (bra degree, ket degree) pairs.
    const SHIFT: [[usize; 3]; 3] = [[0, 1, 3], [2, 4, 0], [5, 0, 0]];
    let dims = shells.map(Shell::n_cart);
    let bcart = b.each_ref().map(Shell::n_cart);
    let dcart = d.each_ref().map(Shell::n_cart);
    for ia in 0..dims[0] {
        for (ib, lb) in left.moments.iter().enumerate() {
            for ic in 0..dims[2] {
                for (id, rd) in right.moments.iter().enumerate() {
                    let mut values = [[0.; 9]; 2];
                    let get = |i: usize, b: usize, j: usize, d: usize| {
                        blocks[SHIFT[i][j]][((ia * bcart[i] + b) * dims[2] + ic) * dcart[j] + d]
                    };
                    for t in 0..9 {
                        let bra = lb[t]
                            .iter()
                            .map(|m| m.weight * get(m.degree, m.cart, 0, id))
                            .sum::<f64>();
                        let ket = rd[t]
                            .iter()
                            .map(|m| m.weight * get(0, ib, m.degree, m.cart))
                            .sum::<f64>();
                        if t < 3 {
                            values[0][t] = bra + ket;
                            values[1][t] = bra - ket;
                        } else {
                            let (k, l) = AXES[t - 3];
                            let cross = |k: usize, l: usize| {
                                let mut sum = 0.0;
                                for p in &lb[k] {
                                    for q in &rd[l] {
                                        sum += p.weight
                                            * q.weight
                                            * get(p.degree, p.cart, q.degree, q.cart);
                                    }
                                }
                                sum
                            };
                            let mixed = if k == l {
                                2.0 * cross(k, l)
                            } else {
                                cross(k, l) + cross(l, k)
                            };
                            values[0][t] = -(bra + ket + mixed);
                            values[1][t] = -(bra + ket - mixed);
                        }
                    }
                    contract([ia, ib, ic, id], values);
                }
            }
        }
    }
}

// Bound the Coulomb norms of a pair with zero, one, or two phase factors.
// Raising a ket Cartesian power preserves its original primitive coefficients.
fn phase_bounds(a: &Shell, b: &[Shell; 3], transform: f64) -> [f64; 3] {
    let mut norm = [0.0_f64; 3];
    let slope = (0..3)
        .map(|k| {
            Linear::about(
                cross(axis(k), difference(a.center(), b[0].center())).map(|x| 0.5 * x),
                b[0].center(),
            )
        })
        .map(|q| q.offset.abs() + q.slope.iter().map(|x| x.abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let mut largest = 0.0_f64;
    for (degree, shell) in b.iter().enumerate() {
        if degree > 0 && slope == 0.0 {
            break;
        }
        let block = eri_block([a, shell, a, shell], EriKernel::Coulomb);
        let width = a.n_cart() * shell.n_cart();
        for i in 0..width {
            largest = largest.max(block[i * (width + 1)].abs().sqrt());
        }
        norm[degree] = largest * transform * slope.powi(degree as i32);
    }
    norm
}

impl Basis {
    /// Contract the London derivatives of the fitted Coulomb energy.
    /// The auxiliary functions carry no field phase. For symmetric D,
    /// the first derivative of the auxiliary charge vanishes.
    pub fn london_rij(
        &self,
        aux: &Basis,
        density: &[f64],
        regularization: crate::MetricRegularization,
    ) -> Result<LondonContraction, IntegralError> {
        use crate::engine::md_eri::{
            coulomb_prefactor, hermite_components, hermite_count, AuxiliaryEt, HermiteClassPlan,
            PrimitiveEt,
        };
        use crate::spherical::shell_transform_ref;
        check_degree(self, 2)?;
        let shells = self.shells();
        let n = self.nao();
        if density.len() != n * n {
            return Err(IntegralError::GammaLengthMismatch {
                expected: n * n,
                got: density.len(),
            });
        }
        let builder = self.eri_3c_builder(aux);
        let bounds = self.schwarz_bounds();
        let aux_bounds = aux.schwarz_aux_bounds();
        let count = builder.bra_pairs().len();
        let chunk = count.div_ceil(rayon::current_num_threads()).max(1);
        let rhs = (0..count)
            .into_par_iter()
            .step_by(chunk)
            .map(|start| {
                builder
                    .contract_density_screened_range(
                        density,
                        &bounds,
                        &aux_bounds,
                        f64::EPSILON / (n * n) as f64,
                        start..(start + chunk).min(count),
                    )
                    .map(|(q, _)| q)
            })
            .try_reduce(
                || vec![0.; aux.nao()],
                |mut a, b| {
                    for (v, w) in a.iter_mut().zip(b) {
                        *v += w;
                    }
                    Ok(a)
                },
            )?;
        let fitted = aux
            .factor_coulomb_metric_with_regularization(regularization)?
            .solve(&rhs)?;
        // Contract the fitted charge once. Each primitive pair then needs one
        // potential through degree la + lb + 2 for all nine London moments.
        let max_aux = aux.shells().iter().map(Shell::l).max().unwrap_or(0);
        let mut sources = vec![Vec::new(); max_aux + 1];
        for (s, start) in aux.shells().iter().zip(aux.offsets()) {
            let cart = (0..s.n_cart())
                .map(|j| {
                    (0..s.n_func())
                        .map(|i| {
                            fitted[start + i]
                                * shell_transform_ref(s)
                                    .map_or(f64::from(i == j), |t| t[i * s.n_cart() + j])
                        })
                        .sum()
                })
                .collect::<Vec<_>>();
            for (p, &alpha) in s.exponents().iter().enumerate() {
                let weights = AuxiliaryEt::new(s.l(), alpha, s.primitive_coeff(p))
                    .cartesian_to_hermite(&cart);
                sources[s.l()].push((s.center(), alpha, weights));
            }
        }
        let max = 2 * shells.iter().map(Shell::l).max().unwrap_or(0) + 2;
        let classes = (0..=max)
            .map(|l| {
                (0..=max_aux)
                    .map(|k| HermiteClassPlan::new(l, k))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let indices = (2..=max)
            .map(|order| {
                let powers = hermite_components(order);
                std::array::from_fn::<_, 3, _>(|d| {
                    hermite_components(order - 2 + d)
                        .iter()
                        .map(|p| powers.binary_search(p).unwrap())
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>();
        let offsets = self.offsets();
        let mut out = LondonContraction::zero(n);
        let pairs: Vec<_> = (0..shells.len())
            .flat_map(|a| (0..a).map(move |b| (a, b)))
            .filter(|&(a, b)| shells[a].center() != shells[b].center())
            .collect();
        let results: Vec<_> = pairs
            .par_iter()
            .map_init(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(radial, work, boys), &(a, b)| {
                    let sa = &shells[a];
                    let sb = &shells[b];
                    let order = sa.l() + sb.l() + 2;
                    let mut potential =
                        std::array::from_fn(|d| vec![0.; sa.n_cart() * n_cart(sb.l() + d)]);
                    for packet in magnetic_products(sa, sb).chunks(4) {
                        let p =
                            std::array::from_fn::<_, 4, _>(|i| &packet[i.min(packet.len() - 1)]);
                        let mut field = vec![[0.; 4]; hermite_count(order)];
                        for (sources, class) in sources.iter().zip(&classes[order]) {
                            for &(center, q, ref weights) in sources {
                                let mass = p.map(|v| v.point[3]);
                                let pq = p.map(|v| std::array::from_fn(|j| v.point[j] - center[j]));
                                class.coulomb.evaluate_lanes(
                                    mass.map(|v| v * q / (v + q)),
                                    pq,
                                    mass.map(|v| coulomb_prefactor(v, q)),
                                    radial,
                                    work,
                                    boys,
                                );
                                class.convolution.contract_aux(weights, radial, &mut field);
                            }
                        }
                        for (lane, p) in packet.iter().enumerate() {
                            for (d, block) in potential.iter_mut().enumerate() {
                                let values = indices[order - 2][d]
                                    .iter()
                                    .map(|&h| field[h][lane])
                                    .collect::<Vec<_>>();
                                PrimitiveEt::from_product(
                                    sa.l(),
                                    sb.l() + d,
                                    p.point[3],
                                    p.pa,
                                    p.pb,
                                    p.coefficient,
                                )
                                .adjoint_accumulate(&values, block);
                            }
                        }
                    }
                    moment_rows(sa, sb, &potential)
                },
            )
            .collect();
        for ((a, b), rows) in pairs.into_iter().zip(results) {
            add_charge_rows(
                &mut out,
                &rows,
                density,
                n,
                [offsets[a], offsets[b]],
                shells[b].n_func(),
            );
        }
        Ok(out)
    }

    /// Contract London derivatives for J + exchange_weight K against a symmetric density.
    pub fn london_contraction(
        &self,
        kernel: EriKernel,
        density: &[f64],
        coulomb: bool,
        exchange_weight: f64,
    ) -> Result<LondonContraction, IntegralError> {
        check_degree(self, 2)?;
        match kernel {
            EriKernel::Coulomb => (),
            EriKernel::Erf { omega } => check_erf_omega(omega),
            EriKernel::Erfc { omega } => check_erfc_omega(omega),
        }
        let n = self.nao();
        if density.len() != n * n {
            return Err(IntegralError::GammaLengthMismatch {
                expected: n * n,
                got: density.len(),
            });
        }
        let shells = self.shells();
        let offsets = self.offsets();
        let raised: Vec<_> = shells
            .iter()
            .map(|shell| std::array::from_fn(|degree| raised(shell, degree)))
            .collect();
        let transform: Vec<f64> = shells
            .iter()
            .map(|s| {
                crate::spherical::shell_transform_ref(s).map_or(1.0, |mat| {
                    mat.chunks_exact(s.n_cart())
                        .map(|row| row.iter().map(|v| v.abs()).sum())
                        .fold(0.0, f64::max)
                })
            })
            .collect();
        let ns = shells.len();
        let bounds: Vec<_> = (0..ns * ns)
            .into_par_iter()
            .map(|p| {
                let (a, b) = (p / ns, p % ns);
                phase_bounds(&shells[a], &raised[b], transform[a] * transform[b])
            })
            .collect();
        let dmax = density.iter().map(|v| v.abs()).fold(0.0, f64::max);
        // Bound the total omitted Fock entry and energy component by roundoff in atomic units.
        let weight = (f64::from(coulomb) + exchange_weight.abs()) * dmax;
        let first_scale = weight * (n as f64).powi(2);
        let second_scale = 0.5 * weight * dmax * (n as f64).powi(4);
        if coulomb && exchange_weight == 0.0 {
            return Ok(coulomb_response(
                self,
                density,
                kernel,
                &raised,
                &bounds,
                first_scale,
                second_scale,
            ));
        }
        let coeff: Vec<_> = shells.iter().map(effective_coeffs).collect();
        // The raised Cartesian shells retain the original primitive coefficients.
        let moments: Vec<_> = (0..ns)
            .flat_map(|a| (0..=a).map(move |b| (a, b)))
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(a, b)| {
                let bra = shell_ref(&shells[a], &coeff[a]);
                let ket = raised[b].each_ref().map(|s| shell_ref(s, &coeff[b]));
                LondonPair {
                    a: bra,
                    b: ket,
                    data: shell_pair_data(bra, ket[0]),
                    moments: pair_moments(&shells[a], &shells[b]),
                }
            })
            .collect();
        // Transform the density once. All eight permutations then contract in
        // Cartesian space. Only the three final Fock matrices need a basis transform.
        let nc = self.nao_cart();
        let cart: Vec<_> = shells
            .iter()
            .scan(0, |offset, s| {
                let start = *offset;
                *offset += s.n_cart();
                Some(start)
            })
            .collect();
        let mut dc = vec![0.; nc * nc];
        for (a, sa) in shells.iter().enumerate() {
            for (b, sb) in shells.iter().enumerate() {
                let block =
                    super::shielding::cart_density(sa, sb, density, n, [offsets[a], offsets[b]]);
                crate::integrals::place_block(&mut dc, nc, cart[a], cart[b], &block, sb.n_cart());
            }
        }
        let pairs: Vec<_> = (0..ns).flat_map(|a| (0..=a).map(move |b| (a, b))).collect();
        let peaks: Vec<_> = (0..ns * ns)
            .map(|i| {
                let (a, b) = (i / ns, i % ns);
                (offsets[a]..offsets[a] + shells[a].n_func())
                    .flat_map(|r| {
                        &density[r * n + offsets[b]..r * n + offsets[b] + shells[b].n_func()]
                    })
                    .fold(0.0_f64, |x, v| x.max(v.abs()))
            })
            .collect();
        let shared: Vec<_> = shells
            .iter()
            .map(|s| Mutex::new(vec![[0.; 3]; s.n_cart() * nc]))
            .collect();
        let partials: Vec<_> = (0..pairs.len())
            .into_par_iter()
            .map(|p| {
                let (a, b) = pairs[p];
                let mut left = vec![[0.; 3]; shells[a].n_cart() * nc];
                let mut right = vec![[0.; 3]; shells[b].n_cart() * nc];
                let mut energy = [0.; 6];
                let [u, v, w] = bounds[a * ns + b];
                for (q, &(c, d)) in pairs[..=p].iter().enumerate() {
                    let [x, y, z] = bounds[c * ns + d];
                    let (ad, bc, ac, bd) = (
                        peaks[a * ns + d],
                        peaks[b * ns + c],
                        peaks[a * ns + c],
                        peaks[b * ns + d],
                    );
                    let jj = f64::from(coulomb);
                    let first_scale = (jj * peaks[a * ns + b].max(peaks[c * ns + d])
                        + exchange_weight.abs() * ad.max(bc).max(ac).max(bd))
                        * (n as f64).powi(2);
                    let second_scale = 0.5
                        * (jj * peaks[a * ns + b] * peaks[c * ns + d]
                            + exchange_weight.abs() * (ad * bc).max(ac * bd))
                        * (n as f64).powi(4);
                    if (v * x + u * y) * first_scale < f64::EPSILON
                        && (w * x + 2. * v * y + u * z) * second_scale < f64::EPSILON
                    {
                        continue;
                    }
                    let degeneracy = (1 + usize::from(a == b))
                        * (1 + usize::from(c == d))
                        * (1 + usize::from(p == q));
                    let kweight = exchange_weight / degeneracy as f64;
                    let jweight = f64::from(coulomb) / degeneracy as f64;
                    let mut ket = if coulomb {
                        vec![[0.; 3]; shells[c].n_cart() * shells[d].n_cart()]
                    } else {
                        Vec::new()
                    };
                    quartet(
                        [&shells[a], &shells[b], &shells[c], &shells[d]],
                        &raised[b],
                        &raised[d],
                        &moments[p],
                        &moments[q],
                        kernel,
                        |[i, j, k, l], [same, opposite]| {
                            let (i, j, k, l) = (cart[a] + i, cart[b] + j, cart[c] + k, cart[d] + l);
                            let (ij, kl, il, kj, ik, lj) = (
                                i * nc + j,
                                k * nc + l,
                                i * nc + l,
                                k * nc + j,
                                i * nc + k,
                                l * nc + j,
                            );
                            let (ad, bc, ac, bd) = (dc[il], dc[kj], dc[ik], dc[lj]);
                            for t in 0..3 {
                                let u = (i - cart[a]) * nc;
                                let v = (j - cart[b]) * nc;
                                left[u + l][t] += same[t] * (kweight * bc);
                                right[v + k][t] -= same[t] * (kweight * ad);
                                left[u + k][t] += opposite[t] * (kweight * bd);
                                right[v + l][t] -= opposite[t] * (kweight * ac);
                                if coulomb {
                                    left[u + j][t] += (same[t] + opposite[t]) * (jweight * dc[kl]);
                                    ket[(k - cart[c]) * shells[d].n_cart() + l - cart[d]][t] +=
                                        (same[t] - opposite[t]) * (jweight * dc[ij]);
                                }
                            }
                            let jenergy = jweight * dc[ij] * dc[kl];
                            let es = 2. * (jenergy + kweight * ad * bc);
                            let eo = 2. * (jenergy + kweight * ac * bd);
                            for t in 0..6 {
                                energy[t] += es * same[t + 3] + eo * opposite[t + 3];
                            }
                        },
                    );
                    if coulomb {
                        let mut slab = shared[c].lock().unwrap();
                        for (i, row) in ket.chunks_exact(shells[d].n_cart()).enumerate() {
                            for (dst, src) in slab[i * nc + cart[d]..].iter_mut().zip(row) {
                                for k in 0..3 {
                                    dst[k] += src[k];
                                }
                            }
                        }
                    }
                }
                merge_rows(&shared[a], &left);
                merge_rows(&shared[b], &right);
                energy
            })
            .collect();
        let energy = std::array::from_fn(|k| partials.iter().map(|v| v[k]).sum());
        let half: Vec<_> = shared
            .into_iter()
            .flat_map(|s| s.into_inner().unwrap())
            .collect();
        let first = std::array::from_fn(|field| {
            let mut full = vec![0.; n * n];
            for (a, sa) in shells.iter().enumerate() {
                for (b, sb) in shells.iter().enumerate() {
                    let mut block = Vec::with_capacity(sa.n_cart() * sb.n_cart());
                    for i in cart[a]..cart[a] + sa.n_cart() {
                        for j in cart[b]..cart[b] + sb.n_cart() {
                            block.push(half[i * nc + j][field] - half[j * nc + i][field]);
                        }
                    }
                    let block = crate::integrals::to_func_1e(block, sa, sb);
                    crate::integrals::place_block(
                        &mut full,
                        n,
                        offsets[a],
                        offsets[b],
                        &block,
                        sb.n_func(),
                    );
                }
            }
            full
        });
        Ok(LondonContraction { first, energy })
    }
}
struct ChargePair {
    ids: [usize; 2],
    density: Vec<f64>,
}

fn moment_rows(a: &Shell, b: &Shell, potential: &[Vec<f64>; 3]) -> [Vec<f64>; 9] {
    let moments = pair_moments(a, b);
    std::array::from_fn(|t| {
        let mut values = Vec::with_capacity(a.n_cart() * b.n_cart());
        for i in 0..a.n_cart() {
            for row in &moments {
                values.push(
                    row[t]
                        .iter()
                        .map(|m| {
                            m.weight * potential[m.degree][i * n_cart(b.l() + m.degree) + m.cart]
                        })
                        .sum(),
                );
            }
        }
        crate::integrals::to_func_1e(values, a, b)
    })
}

fn add_charge_rows(
    out: &mut LondonContraction,
    rows: &[Vec<f64>; 9],
    density: &[f64],
    n: usize,
    offset: [usize; 2],
    nb: usize,
) {
    for (t, block) in rows.iter().enumerate() {
        for (i, row) in block.chunks_exact(nb).enumerate() {
            let u = offset[0] + i;
            for (j, &v) in row.iter().enumerate() {
                let w = offset[1] + j;
                if t < 3 {
                    out.first[t][u * n + w] = v;
                    out.first[t][w * n + u] = -v;
                } else {
                    out.energy[t - 3] -= 2. * density[u * n + w] * v;
                }
            }
        }
    }
}

// The density is symmetric. Its first pair phase sums to zero. In the
// energy trace the two same-pair second derivatives have equal weight.
fn coulomb_response(
    basis: &Basis,
    density: &[f64],
    kernel: EriKernel,
    raised: &[[Shell; 3]],
    bounds: &[[f64; 3]],
    first_scale: f64,
    second_scale: f64,
) -> LondonContraction {
    let shells = basis.shells();
    let offsets = basis.offsets();
    let n = basis.nao();
    let ns = shells.len();
    let mut charges = Vec::new();
    for (c, sc) in shells.iter().enumerate() {
        for (d, sd) in shells[..=c].iter().enumerate() {
            let transform = |s: &Shell, i: usize, j: usize| {
                crate::spherical::shell_transform_ref(s)
                    .map_or(f64::from(i == j), |m| m[i * s.n_cart() + j])
            };
            let mut block = vec![0.0; sc.n_cart() * sd.n_cart()];
            for k in 0..sc.n_cart() {
                for l in 0..sd.n_cart() {
                    for i in 0..sc.n_func() {
                        for j in 0..sd.n_func() {
                            block[k * sd.n_cart() + l] += transform(sc, i, k)
                                * transform(sd, j, l)
                                * density[(offsets[c] + i) * n + offsets[d] + j]
                                * if c == d { 1.0 } else { 2.0 };
                        }
                    }
                }
            }
            charges.push(ChargePair {
                ids: [c, d],
                density: block,
            });
        }
    }
    let pairs: Vec<_> = (0..ns)
        .flat_map(|a| (0..a).map(move |b| [a, b]))
        .filter(|&[a, b]| shells[a].center() != shells[b].center())
        .collect();
    let results: Vec<_> = pairs
        .par_iter()
        .map(|&[a, b]| {
            let sa = &shells[a];
            let sb = &shells[b];
            let mut moments = raised[b]
                .each_ref()
                .map(|s| vec![0.0; sa.n_cart() * s.n_cart()]);
            let bound = bounds[a * ns + b];
            for charge in &charges {
                let [c, d] = charge.ids;
                let q = bounds[c * ns + d][0];
                if q * bound[1] * first_scale < f64::EPSILON
                    && q * bound[2] * 2.0 * second_scale < f64::EPSILON
                {
                    continue;
                }
                for (degree, moment) in moments.iter_mut().enumerate() {
                    let block = eri_block([sa, &raised[b][degree], &shells[c], &shells[d]], kernel);
                    for (v, row) in moment
                        .iter_mut()
                        .zip(block.chunks_exact(charge.density.len()))
                    {
                        *v += row
                            .iter()
                            .zip(&charge.density)
                            .map(|(x, y)| x * y)
                            .sum::<f64>();
                    }
                }
            }
            let phase = std::array::from_fn::<_, 3, _>(|k| {
                Linear::about(
                    cross(axis(k), difference(sa.center(), sb.center())).map(|v| 0.5 * v),
                    sb.center(),
                )
            });
            let mut rows = std::array::from_fn::<_, 9, _>(|_| vec![0.0; sa.n_cart() * sb.n_cart()]);
            for i in 0..sa.n_cart() {
                for (j, &power) in cart_components(sb.l()).iter().enumerate() {
                    let slot = i * sb.n_cart() + j;
                    let sum = |terms: &[(Power, f64)]| {
                        terms
                            .iter()
                            .map(|&(p, w)| {
                                let (l, index) = location(p);
                                w * moments[l - sb.l()][i * n_cart(l) + index]
                            })
                            .sum::<f64>()
                    };
                    for k in 0..3 {
                        rows[k][slot] = sum(&phase[k].times(&[(power, 1.0)]));
                    }
                    for (m, (k, l)) in AXES.into_iter().enumerate() {
                        rows[3 + m][slot] = -sum(&phase[k].times(&phase[l].times(&[(power, 1.0)])));
                    }
                }
            }
            rows.map(|r| crate::integrals::to_func_1e(r, sa, sb))
        })
        .collect();
    let mut out = LondonContraction::zero(n);
    for ([a, b], rows) in pairs.into_iter().zip(results) {
        let nb = shells[b].n_func();
        for i in 0..shells[a].n_func() {
            for j in 0..nb {
                let (mu, nu) = (offsets[a] + i, offsets[b] + j);
                for k in 0..3 {
                    let v = rows[k][i * nb + j];
                    out.first[k][mu * n + nu] = v;
                    out.first[k][nu * n + mu] = -v;
                }
                for m in 0..6 {
                    out.energy[m] += 2.0 * density[mu * n + nu] * rows[3 + m][i * nb + j];
                }
            }
        }
    }
    out
}
