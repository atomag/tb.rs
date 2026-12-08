// SPDX-License-Identifier: LGPL-3.0-or-later
//! Exact analytical Cartesian second derivatives and periodic Bloch dynamical matrices for DFT-D4.
//!
//! This module differentiates the full coupled EEQ2019-D4(BJ)-ATM dispersion energy
//! analytically for isolated molecules (`PeriodicBoundary::None`) and three-dimensional
//! periodic crystals (`PeriodicBoundary::Bulk`), including:
//! - Electronegativity-weighted D4 error-function coordination numbers,
//! - EEQ2019 error-function coordination numbers, smooth CN cap, and constrained linear solve
//!   (0D Gaussian Coulomb and 3D Ewald summation, including $\mathbf{K} = \mathbf{G} + \mathbf{k}_{\mathbf{q}}$
//!   Bloch electrostatics away from $\Gamma$),
//! - Gaussian CN/charge reference weights and atom-pair $C_6$/$C_8$ coefficients,
//! - Rational Becke-Johnson two-body damping and optional quintic smooth distance cutoffs,
//! - Variational three-body Axilrod-Teller-Muto (ATM) dispersion with neutral reference weights.
//!
//! No finite-difference approximations are used anywhere in production evaluation.

use std::f64::consts::{FRAC_2_SQRT_PI, PI, TAU};
use std::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use mctc::data::covalent_radius_full;
use mctc::hyperdual::HyperDual;
use mctc::io::{PeriodicBoundary, Structure};
use nalgebra::{Complex, DMatrix, Matrix3, Vector3};
use ndarray::{Array2, Array4};

use crate::charges::{
    get_eeq_chi, get_eeq_eta, get_eeq_kcnchi, get_eeq_rad, periodic, Eeq2019State, EEQ_CN_MAX,
    EEQ_CUTOFF, EEQ_KCN, EEQ_REG, SQRT_2_OVER_PI,
};
use crate::damping::RationalDampingParameters;
use crate::dispersion::RealspaceCutoff;
use crate::model::{weight_cn, D4Model, D4QMod, DispersionModel};

/// Steepness of D4 error-function coordination counting.
const D4_KCN: f64 = 7.5;
/// Electronegativity scaling prefactor for D4 coordination counting.
const D4_K4: f64 = 4.10451;
/// Electronegativity scaling shift for D4 coordination counting.
const D4_K5: f64 = 19.08857;
/// Electronegativity scaling denominator (`2 * 11.28174^2`) for D4 coordination counting.
const D4_K6: f64 = 2.0 * 11.28174_f64 * 11.28174_f64;

/// Real or complex linear-response scalar for $\Gamma$-point and finite-$\mathbf{q}$ Bloch derivatives.
trait ResponseScalar:
    'static
    + Copy
    + Default
    + PartialEq
    + std::fmt::Debug
    + Add<Output = Self>
    + Sub<Output = Self>
    + Neg<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + AddAssign
    + SubAssign
{
    fn zero() -> Self;
    fn from_real(value: f64) -> Self;
    fn conj(self) -> Self;
    fn phase(angle: f64) -> Self;
    fn is_finite_scalar(self) -> bool;
}

impl ResponseScalar for f64 {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn from_real(value: f64) -> Self {
        value
    }
    #[inline]
    fn conj(self) -> Self {
        self
    }
    #[inline]
    fn phase(_angle: f64) -> Self {
        1.0
    }
    #[inline]
    fn is_finite_scalar(self) -> bool {
        self.is_finite()
    }
}

impl ResponseScalar for Complex<f64> {
    #[inline]
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }
    #[inline]
    fn from_real(value: f64) -> Self {
        Complex::new(value, 0.0)
    }
    #[inline]
    fn conj(self) -> Self {
        Complex::conj(&self)
    }
    #[inline]
    fn phase(angle: f64) -> Self {
        let (s, c) = angle.sin_cos();
        Complex::new(c, s)
    }
    #[inline]
    fn is_finite_scalar(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

#[derive(Clone, Copy)]
struct RadialEdge {
    i: usize,
    j: usize,
    shift: [i32; 3],
    distance: f64,
    unit: [f64; 3],
    f0: f64,
    f1: f64,
    f2: f64,
}

#[derive(Clone, Copy)]
struct AtmNeighborImage {
    shift: [i32; 3],
    vector_from_center: [f64; 3],
    squared: f64,
}

struct AtmNeighborRow {
    atom: usize,
    start: usize,
    end: usize,
}

#[derive(Clone, Copy)]
struct AtmTriple {
    atoms: [usize; 3],
    shift_j: [i32; 3],
    shift_k: [i32; 3],
    distances: [f64; 3],
    units: [[f64; 3]; 3],
    radial_val: f64,
    radial_1: [f64; 3],
    radial_2: [[f64; 3]; 3],
    c9_val: f64,
    c9_1: [f64; 3],
    c9_2: [[f64; 3]; 3],
}

#[derive(Clone, Copy, Default)]
struct WeightDerivs {
    v: f64,
    c: f64,
    q: f64,
    cc: f64,
    cq: f64,
    qq: f64,
}

#[derive(Clone, Copy, Default)]
struct C6PairDerivs {
    val: f64,
    c0: f64,
    q0: f64,
    c1: f64,
    q1: f64,
    c0c0: f64,
    c0q0: f64,
    q0q0: f64,
    c1c1: f64,
    c1q1: f64,
    q1q1: f64,
    c0c1: f64,
    c0q1: f64,
    q0c1: f64,
    q0q1: f64,
}

#[inline]
fn hd_var(value: f64) -> HyperDual {
    HyperDual {
        value,
        x: 1.0,
        y: 1.0,
        xy: 0.0,
    }
}

#[inline]
fn hd_partial(value: f64, index: usize, x: usize, y: usize) -> HyperDual {
    HyperDual {
        value,
        x: f64::from(u8::from(index == x)),
        y: f64::from(u8::from(index == y)),
        xy: 0.0,
    }
}

#[inline]
fn hd_erfc(arg: HyperDual) -> HyperDual {
    let first = -FRAC_2_SQRT_PI * (-arg.value * arg.value).exp();
    arg.compose(libm::erfc(arg.value), first, -2.0 * arg.value * first)
}

#[inline]
fn smooth_switch_hd(distance: HyperDual, cutoff: f64, width: f64) -> HyperDual {
    if width == 0.0 {
        return HyperDual::constant(1.0);
    }
    let w = width.min(cutoff);
    if distance.value <= cutoff - w {
        HyperDual::constant(1.0)
    } else if distance.value >= cutoff {
        HyperDual::constant(0.0)
    } else {
        let x = (HyperDual::constant(cutoff) - distance) / HyperDual::constant(w);
        let value = x.value.powi(3) * (10.0 + x.value * (-15.0 + 6.0 * x.value));
        let first = -30.0 * x.value.powi(2) * (1.0 - x.value).powi(2) / w;
        let second = 60.0 * x.value * (1.0 - x.value) * (1.0 - 2.0 * x.value) / (w * w);
        distance.compose(value, first, second)
    }
}

#[inline]
fn zeta_hd(ga: f64, gi: f64, q_ref: f64, q_mod: HyperDual) -> HyperDual {
    if q_mod.value < 0.0 {
        return HyperDual::constant(ga.exp());
    }
    if q_mod.value <= 1.0e-12 {
        return HyperDual::constant(if q_ref >= 0.0 { ga.exp() } else { 0.0 });
    }
    let arg_val = gi * (1.0 - q_ref / q_mod.value);
    if arg_val < -500.0 {
        return HyperDual::constant(ga.exp());
    }
    if arg_val > 8.0 {
        return HyperDual::constant(0.0);
    }
    let exp_term = ((HyperDual::constant(1.0) - HyperDual::constant(q_ref) / q_mod) * gi).exp();
    let outer = (HyperDual::constant(1.0) - exp_term) * ga;
    if !outer.value.is_finite() || outer.value < -500.0 {
        return HyperDual::constant(0.0);
    }
    let res = outer.exp();
    if res.value.is_finite() && res.x.is_finite() && res.y.is_finite() && res.xy.is_finite() {
        res
    } else {
        HyperDual::constant(if outer.value > 0.0 { ga.exp() } else { 0.0 })
    }
}

#[inline]
fn c6_neutral_hd([c6, ci, cj, cii, cij, cjj]: [f64; 6], di: HyperDual, dj: HyperDual) -> HyperDual {
    HyperDual {
        value: c6,
        x: ci * di.x + cj * dj.x,
        y: ci * di.y + cj * dj.y,
        xy: ci * di.xy
            + cj * dj.xy
            + cii * di.x * di.y
            + cij * (di.x * dj.y + dj.x * di.y)
            + cjj * dj.x * dj.y,
    }
}

use dftd3::geometry::{atm_radial, lattice_translations_with_indices, triple_scale};

/// Prepared analytical second-derivative and Bloch force-matrix evaluator for standard EEQ-D4(BJ)-ATM.
pub struct D4AnalyticalHessian {
    nat: usize,
    periodic: PeriodicBoundary,
    wrap_shifts: Vec<[i32; 3]>,
    canonical: Structure,
    eeq: Eeq2019State,
    energy_two_body: f64,
    energy_three_body: f64,
    gradient: Array2<f64>,
    d4_cn_edges: Vec<RadialEdge>,
    eeq_cn_edges: Vec<RadialEdge>,
    pair_edges: Vec<RadialEdge>,
    atm_triples: Vec<AtmTriple>,
    c6_pairs: Vec<C6PairDerivs>,
    mu_d4: Vec<f64>,
    z0: Vec<f64>,
    eeq_db1: Vec<f64>,
    eeq_db2: Vec<f64>,
    gamma_psi1: Vec<Vector3<f64>>,
    gamma_psi2: Vec<Matrix3<f64>>,
}

impl D4AnalyticalHessian {
    /// Prepare the analytical D4 second-derivative state at `structure`.
    pub fn new(
        structure: &Structure,
        damping: RationalDampingParameters,
        cutoff: RealspaceCutoff,
        cutoff_widths: [f64; 2],
    ) -> Result<Self, String> {
        let nat = structure.natoms;
        if nat == 0
            || structure.elements.len() != nat
            || structure.positions.len() != nat
            || !structure.total_charge.is_finite()
        {
            return Err("DFT-D4 requires a non-empty structure with finite total charge".into());
        }
        if !matches!(
            structure.periodic,
            PeriodicBoundary::None | PeriodicBoundary::Bulk
        ) {
            return Err(
                "DFT-D4 EEQ analytical derivatives support molecules and 3D periodic cells only"
                    .into(),
            );
        }
        if [cutoff.disp2, cutoff.disp3, cutoff.cn]
            .iter()
            .any(|r| !r.is_finite() || *r <= 0.0)
        {
            return Err("DFT-D4 cutoff radii must be finite and positive".into());
        }
        if cutoff_widths.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err("DFT-D4 cutoff widths must be finite and nonnegative".into());
        }
        if [
            damping.s6,
            damping.s8,
            damping.s9,
            damping.a1,
            damping.a2,
            damping.alp,
        ]
        .iter()
        .any(|v| !v.is_finite())
        {
            return Err("DFT-D4 damping parameters must be finite".into());
        }

        let canonical = structure
            .central_cell_canonicalized()
            .map_err(|e| e.to_string())?;
        let mut wrap_shifts = vec![[0_i32; 3]; nat];
        if canonical.periodic == PeriodicBoundary::Bulk {
            let cell = canonical
                .lattice
                .as_ref()
                .ok_or_else(|| "periodic D4 structure requires lattice vectors".to_string())?
                .vectors;
            let inv = cell
                .try_inverse()
                .ok_or_else(|| "periodic D4 lattice is singular".to_string())?;
            for i in 0..nat {
                let diff = inv * (structure.positions[i].coords - canonical.positions[i].coords);
                for axis in 0..3 {
                    let r = diff[axis].round();
                    if !r.is_finite() || (diff[axis] - r).abs() > 1.0e-5 {
                        return Err("failed to resolve integer periodic cell wrap shift".into());
                    }
                    wrap_shifts[i][axis] = r as i32;
                }
            }
        }

        let model = D4Model::new(&canonical, D4QMod::Eeq);
        let species = model.element_indices(&canonical);
        let eeq = Eeq2019State::new(&canonical, canonical.total_charge)
            .ok_or_else(|| "native DFT-D4 EEQ solve failed".to_string())?;
        let q0 = eeq.charges();

        // 1. D4 coordination numbers and radial derivatives.
        let trans_cn = lattice_translations_with_indices(&canonical, cutoff.cn)?;
        let cn_cut2 = cutoff.cn * cutoff.cn;
        let mut cn_d4 = vec![0.0_f64; nat];
        let mut d4_cn_edges = Vec::new();
        for i in 0..nat {
            let izp = species[i];
            for j in 0..=i {
                let jzp = species[j];
                let en_diff = (model.en()[izp] - model.en()[jzp]).abs();
                let den = D4_K4 * (-((en_diff + D4_K5).powi(2)) / D4_K6).exp();
                let rc = model.rcov()[izp] + model.rcov()[jzp];
                let w_pair = if i == j { 0.5 } else { 1.0 };
                for &(shift, tr) in &trans_cn {
                    let vx = canonical.positions[i].x - (canonical.positions[j].x + tr[0]);
                    let vy = canonical.positions[i].y - (canonical.positions[j].y + tr[1]);
                    let vz = canonical.positions[i].z - (canonical.positions[j].z + tr[2]);
                    let r2 = vx * vx + vy * vy + vz * vz;
                    if r2 > cn_cut2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let dist = r2.sqrt();
                    let r_hd = hd_var(dist);
                    let arg = (r_hd - HyperDual::constant(rc)) * (-D4_KCN / rc);
                    let count = (HyperDual::constant(1.0) + arg.erf()) * (0.5 * w_pair * den);
                    cn_d4[i] += count.value;
                    cn_d4[j] += count.value;
                    d4_cn_edges.push(RadialEdge {
                        i,
                        j,
                        shift,
                        distance: dist,
                        unit: [vx / dist, vy / dist, vz / dist],
                        f0: count.value,
                        f1: count.x,
                        f2: count.xy,
                    });
                }
            }
        }

        // 2. EEQ2019 coordination numbers and smooth CN cap derivatives.
        let trans_eeq = lattice_translations_with_indices(&canonical, EEQ_CUTOFF)?;
        let eeq_cut2 = EEQ_CUTOFF * EEQ_CUTOFF;
        let mut cn_eeq_raw = vec![0.0_f64; nat];
        let mut eeq_cn_edges = Vec::new();
        for i in 0..nat {
            let zi = canonical.elements[i].atomic_number() as usize;
            let ri = (4.0 / 3.0) * covalent_radius_full(zi);
            for j in 0..=i {
                let zj = canonical.elements[j].atomic_number() as usize;
                let rcov = ri + (4.0 / 3.0) * covalent_radius_full(zj);
                let w_pair = if i == j { 0.5 } else { 1.0 };
                for &(shift, tr) in &trans_eeq {
                    let vx = canonical.positions[i].x - (canonical.positions[j].x + tr[0]);
                    let vy = canonical.positions[i].y - (canonical.positions[j].y + tr[1]);
                    let vz = canonical.positions[i].z - (canonical.positions[j].z + tr[2]);
                    let r2 = vx * vx + vy * vy + vz * vz;
                    if r2 > eeq_cut2 || r2 < 1.0e-12 {
                        continue;
                    }
                    let dist = r2.sqrt();
                    let r_hd = hd_var(dist);
                    let arg = (r_hd - HyperDual::constant(rcov)) * (-EEQ_KCN / rcov);
                    let count = (HyperDual::constant(1.0) + arg.erf()) * (0.5 * w_pair);
                    cn_eeq_raw[i] += count.value;
                    cn_eeq_raw[j] += count.value;
                    eeq_cn_edges.push(RadialEdge {
                        i,
                        j,
                        shift,
                        distance: dist,
                        unit: [vx / dist, vy / dist, vz / dist],
                        f0: count.value,
                        f1: count.x,
                        f2: count.xy,
                    });
                }
            }
        }

        let cap_limit = EEQ_CN_MAX.exp().ln_1p();
        let mut eeq_db1 = vec![0.0_f64; nat];
        let mut eeq_db2 = vec![0.0_f64; nat];
        for i in 0..nat {
            let z = canonical.elements[i].atomic_number();
            let chi = get_eeq_chi(z);
            let kcnchi = get_eeq_kcnchi(z);
            let raw = cn_eeq_raw[i];
            let capped = cap_limit - (EEQ_CN_MAX - raw).exp().ln_1p();
            let c1 = -(capped - cap_limit).exp_m1();
            let c2 = -c1 * (1.0 - c1);
            let c_hd = hd_var(raw).compose(capped, c1, c2);
            let rhs_hd = HyperDual::constant(-chi)
                + c_hd * kcnchi / (c_hd + HyperDual::constant(EEQ_REG)).sqrt();
            eeq_db1[i] = rhs_hd.x;
            eeq_db2[i] = rhs_hd.xy;
        }

        // 3. Site-local reference weight derivatives (charge-coupled and neutral ATM).
        let mref = model.max_reference_count();
        let mut gw = vec![vec![WeightDerivs::default(); mref]; nat];
        let mut gw_neutral = vec![vec![[0.0_f64; 3]; mref]; nat];
        for i in 0..nat {
            let izp = species[i];
            let nref = model.ref_count[izp];
            let cn_hd = hd_var(cn_d4[i]);
            let mut e_min = f64::INFINITY;
            for iref in 0..nref {
                let cn_ref = model.cn[iref][izp];
                let d0 = cn_d4[i] - cn_ref;
                for igw in 1..=model.ngw[izp][iref] {
                    let wf = (igw as f64) * model.wf;
                    e_min = e_min.min(wf * d0 * d0);
                }
            }
            if !e_min.is_finite() {
                e_min = 0.0;
            }
            let shift_hd = HyperDual::constant(e_min);
            let mut norm = HyperDual::constant(0.0);
            for iref in 0..nref {
                let cn_ref = model.cn[iref][izp];
                for igw in 1..=model.ngw[izp][iref] {
                    let wf = (igw as f64) * model.wf;
                    let diff = cn_hd - HyperDual::constant(cn_ref);
                    norm = norm + (diff * diff * (-wf) + shift_hd).exp();
                }
            }
            let inv_norm_finite = norm.value > 0.0
                && norm.value.is_finite()
                && norm.x.is_finite()
                && norm.xy.is_finite();
            let inv_norm = if inv_norm_finite {
                norm.recip()
            } else {
                HyperDual::constant(0.0)
            };
            let maxcn = (0..nref)
                .map(|jref| model.cn[jref][izp])
                .fold(0.0_f64, f64::max);

            let zi = model.zeff[izp];
            let gi = model.eta[izp] * model.gc;
            let q_hd = hd_var(q0[i] + zi);
            let q0_hd = hd_var(zi);

            for iref in 0..nref {
                let cn_ref = model.cn[iref][izp];
                let gwk = if inv_norm_finite {
                    let mut expw = HyperDual::constant(0.0);
                    for igw in 1..=model.ngw[izp][iref] {
                        let wf = (igw as f64) * model.wf;
                        let diff = cn_hd - HyperDual::constant(cn_ref);
                        expw = expw + (diff * diff * (-wf) + shift_hd).exp();
                    }
                    let val = expw * inv_norm;
                    if val.value.is_finite() && val.x.is_finite() && val.xy.is_finite() {
                        val
                    } else {
                        HyperDual::constant(if (maxcn - cn_ref).abs() < 1.0e-12 {
                            1.0
                        } else {
                            0.0
                        })
                    }
                } else {
                    let _ = weight_cn(model.wf, cn_d4[i], cn_ref);
                    HyperDual::constant(if (maxcn - cn_ref).abs() < 1.0e-12 {
                        1.0
                    } else {
                        0.0
                    })
                };

                let q_ref = model.q[iref][izp] + zi;
                let z_hd = zeta_hd(model.ga, gi, q_ref, q_hd);
                let z0_val = zeta_hd(model.ga, gi, q_ref, q0_hd).value;

                gw[i][iref] = WeightDerivs {
                    v: gwk.value * z_hd.value,
                    c: gwk.x * z_hd.value,
                    q: gwk.value * z_hd.x,
                    cc: gwk.xy * z_hd.value,
                    cq: gwk.x * z_hd.x,
                    qq: gwk.value * z_hd.xy,
                };
                gw_neutral[i][iref] = [gwk.value * z0_val, gwk.x * z0_val, gwk.xy * z0_val];
            }
        }

        // 4. Pairwise C6 tables (charge-coupled for 2-body and neutral for 3-body ATM).
        let mut c6_pairs = vec![C6PairDerivs::default(); nat * nat];
        let mut c6_neutral = vec![[0.0_f64; 6]; nat * nat];
        for i in 0..nat {
            let izp = species[i];
            let ni = model.ref_count[izp];
            for j in 0..nat {
                let jzp = species[j];
                let nj = model.ref_count[jzp];
                let mut acc = C6PairDerivs::default();
                let mut acc0 = [0.0_f64; 6];
                for iref in 0..ni {
                    let gi = gw[i][iref];
                    let gi0 = gw_neutral[i][iref];
                    let mut sv = 0.0;
                    let mut sc = 0.0;
                    let mut sq = 0.0;
                    let mut scc = 0.0;
                    let mut scq = 0.0;
                    let mut sqq = 0.0;
                    let mut s0v = 0.0;
                    let mut s0c = 0.0;
                    let mut s0cc = 0.0;
                    for jref in 0..nj {
                        let refc6 = model.c6[izp][jzp][iref][jref];
                        let gj = gw[j][jref];
                        sv += refc6 * gj.v;
                        sc += refc6 * gj.c;
                        sq += refc6 * gj.q;
                        scc += refc6 * gj.cc;
                        scq += refc6 * gj.cq;
                        sqq += refc6 * gj.qq;
                        let gj0 = gw_neutral[j][jref];
                        s0v += refc6 * gj0[0];
                        s0c += refc6 * gj0[1];
                        s0cc += refc6 * gj0[2];
                    }
                    acc.val += gi.v * sv;
                    acc.c0 += gi.c * sv;
                    acc.q0 += gi.q * sv;
                    acc.c1 += gi.v * sc;
                    acc.q1 += gi.v * sq;
                    acc.c0c0 += gi.cc * sv;
                    acc.c0q0 += gi.cq * sv;
                    acc.q0q0 += gi.qq * sv;
                    acc.c1c1 += gi.v * scc;
                    acc.c1q1 += gi.v * scq;
                    acc.q1q1 += gi.v * sqq;
                    acc.c0c1 += gi.c * sc;
                    acc.c0q1 += gi.c * sq;
                    acc.q0c1 += gi.q * sc;
                    acc.q0q1 += gi.q * sq;

                    acc0[0] += gi0[0] * s0v;
                    acc0[1] += gi0[1] * s0v;
                    acc0[2] += gi0[0] * s0c;
                    acc0[3] += gi0[2] * s0v;
                    acc0[4] += gi0[1] * s0c;
                    acc0[5] += gi0[0] * s0cc;
                }
                c6_pairs[i * nat + j] = acc;
                c6_neutral[i * nat + j] = acc0;
            }
        }

        // 5. Two-body BJ dispersion edges and primal accumulations.
        let mut energy_two_body = 0.0_f64;
        let mut gradient = Array2::<f64>::zeros((nat, 3));
        let mut mu_d4 = vec![0.0_f64; nat];
        let mut v0 = vec![0.0_f64; nat];
        let mut pair_edges = Vec::new();
        if !(nat < 2 && canonical.periodic == PeriodicBoundary::None) {
            let trans_disp2 = lattice_translations_with_indices(&canonical, cutoff.disp2)?;
            let disp2_cut2 = cutoff.disp2 * cutoff.disp2;
            for i in 0..nat {
                let izp = species[i];
                for j in 0..=i {
                    let jzp = species[j];
                    let rrij = 3.0 * model.r4r2()[izp] * model.r4r2()[jzp];
                    let r0ij = damping.a1 * rrij.sqrt() + damping.a2;
                    let r0ij6 = r0ij.powi(6);
                    let r0ij8 = r0ij.powi(8);
                    let w_pair = if i == j { 0.5 } else { 1.0 };
                    let c6 = c6_pairs[i * nat + j];
                    for &(shift, tr) in &trans_disp2 {
                        let vx = canonical.positions[i].x - (canonical.positions[j].x + tr[0]);
                        let vy = canonical.positions[i].y - (canonical.positions[j].y + tr[1]);
                        let vz = canonical.positions[i].z - (canonical.positions[j].z + tr[2]);
                        let r2 = vx * vx + vy * vy + vz * vz;
                        if r2 > disp2_cut2 || r2 < f64::EPSILON {
                            continue;
                        }
                        let dist = r2.sqrt();
                        let r_hd = hd_var(dist);
                        let r2_hd = r_hd * r_hd;
                        let r4_hd = r2_hd * r2_hd;
                        let r6_hd = r4_hd * r2_hd;
                        let r8_hd = r4_hd * r4_hd;
                        let t6 = (r6_hd + HyperDual::constant(r0ij6)).recip();
                        let t8 = (r8_hd + HyperDual::constant(r0ij8)).recip();
                        let sw = smooth_switch_hd(r_hd, cutoff.disp2, cutoff_widths[0]);
                        let kern = (t6 * damping.s6 + t8 * (damping.s8 * rrij)) * sw * (-w_pair);

                        let unit = [vx / dist, vy / dist, vz / dist];
                        energy_two_body += c6.val * kern.value;
                        let g_pref = c6.val * kern.x;
                        for axis in 0..3 {
                            gradient[[i, axis]] += g_pref * unit[axis];
                            gradient[[j, axis]] -= g_pref * unit[axis];
                        }
                        mu_d4[i] += kern.value * c6.c0;
                        mu_d4[j] += kern.value * c6.c1;
                        v0[i] += kern.value * c6.q0;
                        v0[j] += kern.value * c6.q1;

                        pair_edges.push(RadialEdge {
                            i,
                            j,
                            shift,
                            distance: dist,
                            unit,
                            f0: kern.value,
                            f1: kern.x,
                            f2: kern.xy,
                        });
                    }
                }
            }
        }

        // 6. Three-body ATM dispersion triples and primal accumulations.
        let mut energy_three_body = 0.0_f64;
        let mut atm_triples = Vec::new();
        if !(nat < 2 && canonical.periodic == PeriodicBoundary::None)
            && damping.s9.abs() >= f64::EPSILON
        {
            let trans_disp3 = lattice_translations_with_indices(&canonical, cutoff.disp3)?;
            let disp3_cut2 = cutoff.disp3 * cutoff.disp3;
            let mut rows: Vec<AtmNeighborRow> = Vec::with_capacity(nat);
            let mut images: Vec<AtmNeighborImage> = Vec::new();

            for i in 0..nat {
                rows.clear();
                images.clear();
                let origin = canonical.positions[i];
                for atom in 0..=i {
                    let pos = canonical.positions[atom];
                    let start = images.len();
                    for &(shift, tr) in &trans_disp3 {
                        let vec_from_center = [
                            pos.x + tr[0] - origin.x,
                            pos.y + tr[1] - origin.y,
                            pos.z + tr[2] - origin.z,
                        ];
                        let sq = vec_from_center[0] * vec_from_center[0]
                            + vec_from_center[1] * vec_from_center[1]
                            + vec_from_center[2] * vec_from_center[2];
                        if !(sq > disp3_cut2 || sq < f64::EPSILON) {
                            images.push(AtmNeighborImage {
                                shift,
                                vector_from_center: vec_from_center,
                                squared: sq,
                            });
                        }
                    }
                    if images.len() != start {
                        rows.push(AtmNeighborRow {
                            atom,
                            start,
                            end: images.len(),
                        });
                    }
                }

                let izp = species[i];
                for (jrow, row_j) in rows.iter().enumerate() {
                    let j = row_j.atom;
                    let jzp = species[j];
                    let r0_01 = damping.a1 * (3.0 * model.r4r2()[izp] * model.r4r2()[jzp]).sqrt()
                        + damping.a2;

                    for img_j in &images[row_j.start..row_j.end] {
                        let r0 = img_j.squared.sqrt();
                        // v_0 = R_i - (R_j + T_j) = -vector_from_center(j)
                        let u0 = [
                            -img_j.vector_from_center[0] / r0,
                            -img_j.vector_from_center[1] / r0,
                            -img_j.vector_from_center[2] / r0,
                        ];

                        for row_k in &rows[..=jrow] {
                            let k = row_k.atom;
                            let kzp = species[k];
                            let r0_02 = damping.a1
                                * (3.0 * model.r4r2()[izp] * model.r4r2()[kzp]).sqrt()
                                + damping.a2;
                            let r0_12 = damping.a1
                                * (3.0 * model.r4r2()[jzp] * model.r4r2()[kzp]).sqrt()
                                + damping.a2;
                            let rational_r0 = r0_01 * r0_02 * r0_12;
                            let scale = damping.s9 * triple_scale(i, j, k);

                            // Neutral C9 derivatives depend only on (i, j, k), not on lattice images!
                            let c6_ij = c6_neutral[i * nat + j];
                            let c6_ik = c6_neutral[i * nat + k];
                            let c6_jk = c6_neutral[j * nat + k];
                            let c6_prod_val = c6_ij[0] * c6_ik[0] * c6_jk[0];
                            if c6_prod_val == 0.0 {
                                continue;
                            }
                            let c6_sign = c6_prod_val.signum();
                            let mut c9_val = 0.0;
                            let mut c9_1 = [0.0_f64; 3];
                            let mut c9_2 = [[0.0_f64; 3]; 3];
                            for x in 0..3 {
                                for y in 0..=x {
                                    let [ci, cj, ck] =
                                        std::array::from_fn(|s| hd_partial(0.0, s, x, y));
                                    let prod = c6_neutral_hd(c6_ij, ci, cj)
                                        * c6_neutral_hd(c6_ik, ci, ck)
                                        * c6_neutral_hd(c6_jk, cj, ck);
                                    let signed_prod = prod * c6_sign;
                                    let c9_hd = if signed_prod.value > 1.0e-30 {
                                        let r = signed_prod.sqrt();
                                        if r.value.is_finite()
                                            && r.x.is_finite()
                                            && r.y.is_finite()
                                            && r.xy.is_finite()
                                        {
                                            r
                                        } else {
                                            HyperDual::constant(0.0)
                                        }
                                    } else {
                                        HyperDual::constant(0.0)
                                    };
                                    if x == 0 && y == 0 {
                                        c9_val = c9_hd.value;
                                    }
                                    if x == y {
                                        c9_1[x] = c9_hd.x;
                                    }
                                    c9_2[x][y] = c9_hd.xy;
                                    c9_2[y][x] = c9_hd.xy;
                                }
                            }

                            for img_k in &images[row_k.start..row_k.end] {
                                // v_2 = (R_j + T_j) - (R_k + T_k) = vec_j - vec_k
                                let v2 = [
                                    img_j.vector_from_center[0] - img_k.vector_from_center[0],
                                    img_j.vector_from_center[1] - img_k.vector_from_center[1],
                                    img_j.vector_from_center[2] - img_k.vector_from_center[2],
                                ];
                                let r2_sq = v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2];
                                if r2_sq > disp3_cut2 || r2_sq < f64::EPSILON {
                                    continue;
                                }
                                let r1 = img_k.squared.sqrt();
                                let r2 = r2_sq.sqrt();
                                let u1 = [
                                    -img_k.vector_from_center[0] / r1,
                                    -img_k.vector_from_center[1] / r1,
                                    -img_k.vector_from_center[2] / r1,
                                ];
                                let u2 = [v2[0] / r2, v2[1] / r2, v2[2] / r2];
                                let distances = [r0, r1, r2];
                                let units = [u0, u1, u2];

                                let mut radial_val = 0.0;
                                let mut radial_1 = [0.0_f64; 3];
                                let mut radial_2 = [[0.0_f64; 3]; 3];
                                for x in 0..3 {
                                    for y in 0..=x {
                                        let r = std::array::from_fn::<_, 3, _>(|e| {
                                            hd_partial(distances[e], e, x, y)
                                        });
                                        let mut fdmp = atm_radial(r, rational_r0, damping.alp) * scale;
                                        for r_edge in r {
                                            fdmp = fdmp
                                                * smooth_switch_hd(
                                                    r_edge,
                                                    cutoff.disp3,
                                                    cutoff_widths[1],
                                                );
                                        }
                                        let rad = fdmp;
                                        if x == 0 && y == 0 {
                                            radial_val = rad.value;
                                        }
                                        if x == y {
                                            radial_1[x] = rad.x;
                                        }
                                        radial_2[x][y] = rad.xy;
                                        radial_2[y][x] = rad.xy;
                                    }
                                }

                                energy_three_body += radial_val * c9_val;
                                let atoms = [i, j, k];
                                const EDGE_SLOTS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
                                for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                                    let df = radial_1[e] * c9_val;
                                    for axis in 0..3 {
                                        gradient[[atoms[sa], axis]] += df * units[e][axis];
                                        gradient[[atoms[sb], axis]] -= df * units[e][axis];
                                    }
                                }
                                for s in 0..3 {
                                    mu_d4[atoms[s]] += radial_val * c9_1[s];
                                }

                                atm_triples.push(AtmTriple {
                                    atoms,
                                    shift_j: img_j.shift,
                                    shift_k: img_k.shift,
                                    distances,
                                    units,
                                    radial_val,
                                    radial_1,
                                    radial_2,
                                    c9_val,
                                    c9_1,
                                    c9_2,
                                });
                            }
                        }
                    }
                }
            }
        }

        // 7. Primal D4 CN chain gradient.
        for edge in &d4_cn_edges {
            if edge.i != edge.j {
                let pref = (mu_d4[edge.i] + mu_d4[edge.j]) * edge.f1;
                for axis in 0..3 {
                    gradient[[edge.i, axis]] += pref * edge.unit[axis];
                    gradient[[edge.j, axis]] -= pref * edge.unit[axis];
                }
            }
        }

        // 8. Primal EEQ adjoint z0, EEQ CN chain gradient, and Gamma EEQ Coulomb tables.
        let z0 = eeq
            .solve_zero_sum(&v0)
            .ok_or_else(|| "native DFT-D4 EEQ adjoint solve failed".to_string())?;
        for edge in &eeq_cn_edges {
            if edge.i != edge.j {
                let pref = (z0[edge.i] * eeq_db1[edge.i] + z0[edge.j] * eeq_db1[edge.j]) * edge.f1;
                for axis in 0..3 {
                    gradient[[edge.i, axis]] += pref * edge.unit[axis];
                    gradient[[edge.j, axis]] -= pref * edge.unit[axis];
                }
            }
        }

        let (gamma_psi1, gamma_psi2) = build_gamma_coulomb_tables(&canonical, &eeq)?;
        for i in 0..nat {
            for b in 0..nat {
                let w = z0[i] * q0[b] + q0[i] * z0[b];
                let g = gamma_psi1[i * nat + b];
                for axis in 0..3 {
                    gradient[[i, axis]] += w * g[axis];
                }
            }
        }

        Ok(Self {
            nat,
            periodic: canonical.periodic,
            wrap_shifts,
            canonical,
            eeq,
            energy_two_body,
            energy_three_body,
            gradient,
            d4_cn_edges,
            eeq_cn_edges,
            pair_edges,
            atm_triples,
            c6_pairs,
            mu_d4,
            z0,
            eeq_db1,
            eeq_db2,
            gamma_psi1,
            gamma_psi2,
        })
    }

    /// Total analytical D4 dispersion energy (`two_body + three_body`) in Hartree.
    pub fn energy(&self) -> f64 {
        self.energy_two_body + self.energy_three_body
    }

    /// Two-body and three-body dispersion energy components in Hartree.
    pub fn energy_components(&self) -> (f64, f64) {
        (self.energy_two_body, self.energy_three_body)
    }

    /// Analytical Cartesian energy gradient `(natoms, 3)` in Hartree/Bohr.
    pub fn gradient(&self) -> &Array2<f64> {
        &self.gradient
    }

    /// Analytical Cartesian Hessian `(natoms, natoms, 3, 3)` in Hartree/Bohr².
    pub fn hessian(&self) -> Result<Array4<f64>, String> {
        let dof = 3 * self.nat;
        let mat = self.assemble_gamma_real_matrix()?;
        let mut out = Array4::<f64>::zeros((self.nat, self.nat, 3, 3));
        for a in 0..self.nat {
            for alpha in 0..3 {
                let row = 3 * a + alpha;
                for b in 0..self.nat {
                    for beta in 0..3 {
                        let col = 3 * b + beta;
                        // Symmetrize floating-point roundoff (~1e-16).
                        out[[a, b, alpha, beta]] =
                            0.5 * (mat[row * dof + col] + mat[col * dof + row]);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Apply the analytical Cartesian Hessian to one `(natoms, 3)` displacement vector.
    pub fn hessian_vector(&self, direction: &Array2<f64>) -> Result<Array2<f64>, String> {
        if direction.dim() != (self.nat, 3) || direction.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "DFT-D4 Hessian direction must be finite with shape ({}, 3)",
                self.nat
            ));
        }
        let mut v = vec![0.0_f64; 3 * self.nat];
        for i in 0..self.nat {
            for axis in 0..3 {
                v[3 * i + axis] = direction[[i, axis]];
            }
        }
        let out = self.apply_gamma_real(&v, 1)?;
        Array2::from_shape_vec((self.nat, 3), out).map_err(|e| e.to_string())
    }

    /// Apply the analytical Cartesian Hessian to `nrhs` row directions `(nrhs, 3 * natoms)`.
    pub fn hessian_block(&self, directions: &Array2<f64>) -> Result<Array2<f64>, String> {
        let dof = 3 * self.nat;
        if directions.ncols() != dof || directions.iter().any(|x| !x.is_finite()) {
            return Err(format!(
                "DFT-D4 Hessian block directions must be finite with shape (nrhs, {dof})"
            ));
        }
        let nrhs = directions.nrows();
        if nrhs == 0 {
            return Ok(Array2::zeros((0, dof)));
        }
        // Pack into column-major input `v` of shape `(dof, nrhs)` stored row-major `v[d * nrhs + r]`.
        let mut v = vec![0.0_f64; dof * nrhs];
        for r in 0..nrhs {
            for d in 0..dof {
                v[d * nrhs + r] = directions[[r, d]];
            }
        }
        let hv = self.apply_gamma_real(&v, nrhs)?;
        let mut out = Array2::<f64>::zeros((nrhs, dof));
        for r in 0..nrhs {
            for d in 0..dof {
                out[[r, d]] = hv[d * nrhs + r];
            }
        }
        Ok(out)
    }

    /// Analytical primitive-cell Bloch dynamical force-constant matrix `(3 * natoms, 3 * natoms)`
    /// in Hartree/Bohr² at fractional wavevector `q_fractional`, using the phase convention
    /// $\Phi_{\alpha\beta}(\mathbf{q}) = \sum_{\mathbf{S}} H_{(a,\mathbf{0}),(b,\mathbf{S})} e^{-2\pi i \mathbf{q}\cdot\mathbf{S}}$.
    pub fn force_matrix_at_q(
        &self,
        q_fractional: [f64; 3],
    ) -> Result<Array2<Complex<f64>>, String> {
        if q_fractional.iter().any(|x| !x.is_finite()) {
            return Err("DFT-D4 force matrix q-point must be finite".into());
        }
        if self.periodic == PeriodicBoundary::None && q_fractional.iter().any(|&q| q != 0.0) {
            return Err(
                "nonzero q component along a nonperiodic DFT-D4 molecular direction".into(),
            );
        }
        let q_red = if self.periodic == PeriodicBoundary::Bulk {
            q_fractional.map(|q| q - q.round())
        } else {
            [0.0; 3]
        };
        let is_gamma = q_red.iter().all(|q| q.abs() <= 1.0e-14);
        let dof = 3 * self.nat;

        let mut matrix = if is_gamma {
            let real_mat = self.assemble_gamma_real_matrix()?;
            Array2::from_shape_fn((dof, dof), |(r, c)| {
                Complex::new(0.5 * (real_mat[r * dof + c] + real_mat[c * dof + r]), 0.0)
            })
        } else {
            let (q_psi0, q_psi1, q_psi2) =
                build_bloch_coulomb_tables(&self.canonical, &self.eeq, q_red)?;
            let a_q = DMatrix::from_fn(self.nat, self.nat, |r, c| q_psi0[r * self.nat + c]);
            let lu_q = a_q.lu();
            let solve_q =
                |rhs: &[Complex<f64>], nrhs: usize| -> Result<Vec<Complex<f64>>, String> {
                    let rhs_mat = DMatrix::from_fn(self.nat, nrhs, |r, k| rhs[r * nrhs + k]);
                    let sol = lu_q
                        .solve(&rhs_mat)
                        .ok_or_else(|| "periodic Bloch EEQ linear solve failed".to_string())?;
                    let mut out = vec![Complex::new(0.0, 0.0); self.nat * nrhs];
                    for r in 0..self.nat {
                        for k in 0..nrhs {
                            let val = sol[(r, k)];
                            if !val.re.is_finite() || !val.im.is_finite() {
                                return Err("nonfinite periodic Bloch EEQ charge response".into());
                            }
                            out[r * nrhs + k] = val;
                        }
                    }
                    Ok(out)
                };
            let raw = self.assemble_bloch_matrix(q_red, &q_psi1, &q_psi2, &solve_q)?;
            let mut m = Array2::from_shape_fn((dof, dof), |(r, c)| raw[r * dof + c]);
            // Apply origin-cell unitary gauge if input coordinates crossed periodic boundaries.
            if self.wrap_shifts.iter().any(|s| *s != [0, 0, 0]) {
                let atom_phases: Vec<Complex<f64>> = self
                    .wrap_shifts
                    .iter()
                    .map(|s| {
                        let angle = -TAU
                            * (q_fractional[0] * f64::from(s[0])
                                + q_fractional[1] * f64::from(s[1])
                                + q_fractional[2] * f64::from(s[2]));
                        Complex::<f64>::phase(angle)
                    })
                    .collect();
                for i in 0..self.nat {
                    let pi = atom_phases[i];
                    for j in 0..self.nat {
                        let factor = pi * atom_phases[j].conj();
                        for a in 0..3 {
                            for b in 0..3 {
                                m[[3 * i + a, 3 * j + b]] *= factor;
                            }
                        }
                    }
                }
            }
            // Enforce exact numerical Hermiticity (removing ~1e-16 roundoff).
            for r in 0..dof {
                m[[r, r]] = Complex::new(m[[r, r]].re, 0.0);
                for c in 0..r {
                    let avg = (m[[r, c]] + m[[c, r]].conj()) * 0.5;
                    m[[r, c]] = avg;
                    m[[c, r]] = avg.conj();
                }
            }
            m
        };

        if matrix
            .iter()
            .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err("nonfinite DFT-D4 monochromatic force matrix".into());
        }
        for r in 0..dof {
            matrix[[r, r]].im = 0.0;
        }
        Ok(matrix)
    }

    fn assemble_gamma_real_matrix(&self) -> Result<Vec<f64>, String> {
        let solve_real = |rhs: &[f64], cols: usize| -> Result<Vec<f64>, String> {
            let mut out = vec![0.0_f64; self.nat * cols];
            let mut col_buf = vec![0.0_f64; self.nat];
            for k in 0..cols {
                for i in 0..self.nat {
                    col_buf[i] = rhs[i * cols + k];
                }
                let solved = self.eeq.solve_zero_sum(&col_buf).ok_or_else(|| {
                    let bad = col_buf.iter().position(|v| !v.is_finite());
                    format!(
                        "DFT-D4 EEQ tangent linear solve failed (col={k}, bad_atom={bad:?})"
                    )
                })?;
                for i in 0..self.nat {
                    out[i * cols + k] = solved[i];
                }
            }
            Ok(out)
        };
        self.assemble_bloch_matrix(
            [0.0; 3],
            &self.gamma_psi1,
            &self.gamma_psi2,
            &solve_real,
        )
    }

    /// Factored analytical `(3*nat, 3*nat)` Bloch / Gamma force-constant matrix assembly.
    ///
    /// Exploits the exact sparse-stencil + `(nat, nat)` intermediate CN/charge bottleneck
    /// of DFT-D4 so 2-body pairs and 3-body ATM triples scatter in `O(N_pairs + N_triples)`
    /// independent of `3*nat`, followed by dense `(dof, nat) * (nat, dof)` contractions.
    fn assemble_bloch_matrix<T, F>(
        &self,
        q_red: [f64; 3],
        q_psi1: &[Vector3<T>],
        q_psi2: &[Matrix3<T>],
        solve_eeq: &F,
    ) -> Result<Vec<T>, String>
    where
        T: ResponseScalar,
        F: Fn(&[T], usize) -> Result<Vec<T>, String>,
    {
        let nat = self.nat;
        let dof = 3 * nat;
        let shift_phase = |s: [i32; 3]| -> T {
            let angle = -TAU
                * (q_red[0] * f64::from(s[0])
                    + q_red[1] * f64::from(s[1])
                    + q_red[2] * f64::from(s[2]));
            T::phase(angle)
        };

        // 1. Forward D4 and EEQ CN Jacobians on identity displacements: O(N_edges).
        let mut d_cn_d4 = vec![T::zero(); nat * dof];
        forward_cn_edges_identity(&self.d4_cn_edges, dof, &shift_phase, &mut d_cn_d4);

        let mut d_cn_eeq = vec![T::zero(); nat * dof];
        forward_cn_edges_identity(&self.eeq_cn_edges, dof, &shift_phase, &mut d_cn_eeq);

        let q0 = self.eeq.charges();
        let m_q_v = apply_coulomb_first_deriv_identity(nat, q0, &self.gamma_psi1, q_psi1);
        let mut rhs_q = vec![T::zero(); nat * dof];
        for i in 0..nat {
            let db1 = self.eeq_db1[i];
            let base = i * dof;
            for k in 0..dof {
                rhs_q[base + k] = d_cn_eeq[base + k] * db1 - m_q_v[base + k];
            }
        }
        let d_q = solve_eeq(&rhs_q, dof)?;

        // 2. Factored O(N_pairs + N_triples) pass accumulating direct r-r blocks and
        //    compact (dof x nat) / (nat x nat) CN & charge coupling matrices.
        let mut out_r = vec![T::zero(); dof * dof];
        let mut j_rc = vec![T::zero(); dof * nat];
        let mut j_rq = vec![T::zero(); dof * nat];
        let mut out_cn = vec![T::zero(); nat * dof];
        let mut out_q = vec![T::zero(); nat * dof];
        let mut h_cc = vec![T::zero(); nat * nat];
        let mut h_cq = vec![T::zero(); nat * nat];
        let mut h_qc = vec![T::zero(); nat * nat];
        let mut h_qq = vec![T::zero(); nat * nat];

        for edge in &self.pair_edges {
            let i = edge.i;
            let j = edge.j;
            let psi = shift_phase(edge.shift);
            let psi_conj = psi.conj();
            let c6 = self.c6_pairs[i * nat + j];
            let lateral_scale = c6.val * edge.f1 / edge.distance;
            let rad2_scale = c6.val * edge.f2;
            let u = edge.unit;

            for &(col_atom, mult) in &[(i, T::from_real(1.0)), (j, -psi)] {
                for beta in 0..3 {
                    let k = 3 * col_atom + beta;
                    let dot_r = mult * u[beta];
                    let dot_p_r = dot_r * rad2_scale;
                    for alpha in 0..3 {
                        let dw_alpha = if alpha == beta { mult } else { T::zero() };
                        let dg = dot_p_r * u[alpha] + (dw_alpha - dot_r * u[alpha]) * lateral_scale;
                        out_r[(3 * i + alpha) * dof + k] += dg;
                        out_r[(3 * j + alpha) * dof + k] -= psi_conj * dg;
                    }
                    let dk0 = dot_r * edge.f1;
                    out_cn[i * dof + k] += dk0 * c6.c0;
                    out_q[i * dof + k] += dk0 * c6.q0;
                    out_cn[j * dof + k] += psi_conj * (dk0 * c6.c1);
                    out_q[j * dof + k] += psi_conj * (dk0 * c6.q1);
                }
            }

            for alpha in 0..3 {
                let fu = edge.f1 * u[alpha];
                let ri = (3 * i + alpha) * nat;
                let rj = (3 * j + alpha) * nat;
                j_rc[ri + i] += T::from_real(fu * c6.c0);
                j_rc[ri + j] += psi * (fu * c6.c1);
                j_rc[rj + i] -= psi_conj * (fu * c6.c0);
                j_rc[rj + j] -= T::from_real(fu * c6.c1);

                j_rq[ri + i] += T::from_real(fu * c6.q0);
                j_rq[ri + j] += psi * (fu * c6.q1);
                j_rq[rj + i] -= psi_conj * (fu * c6.q0);
                j_rq[rj + j] -= T::from_real(fu * c6.q1);
            }

            let f0 = edge.f0;
            h_cc[i * nat + i] += T::from_real(c6.c0c0 * f0);
            h_cc[i * nat + j] += psi * (c6.c0c1 * f0);
            h_cc[j * nat + i] += psi_conj * (c6.c0c1 * f0);
            h_cc[j * nat + j] += T::from_real(c6.c1c1 * f0);

            h_cq[i * nat + i] += T::from_real(c6.c0q0 * f0);
            h_cq[i * nat + j] += psi * (c6.c0q1 * f0);
            h_cq[j * nat + i] += psi_conj * (c6.q0c1 * f0);
            h_cq[j * nat + j] += T::from_real(c6.c1q1 * f0);

            h_qc[i * nat + i] += T::from_real(c6.c0q0 * f0);
            h_qc[i * nat + j] += psi * (c6.q0c1 * f0);
            h_qc[j * nat + i] += psi_conj * (c6.c0q1 * f0);
            h_qc[j * nat + j] += T::from_real(c6.c1q1 * f0);

            h_qq[i * nat + i] += T::from_real(c6.q0q0 * f0);
            h_qq[i * nat + j] += psi * (c6.q0q1 * f0);
            h_qq[j * nat + i] += psi_conj * (c6.q0q1 * f0);
            h_qq[j * nat + j] += T::from_real(c6.q1q1 * f0);
        }

        const EDGE_SLOTS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        for triple in &self.atm_triples {
            let psi = [
                T::from_real(1.0),
                shift_phase(triple.shift_j),
                shift_phase(triple.shift_k),
            ];
            let psi_conj = [psi[0].conj(), psi[1].conj(), psi[2].conj()];
            let atoms = triple.atoms;

            // Direct coordinate perturbation along each of the 3 vertex slots x 3 axes (9 columns).
            for slot_p in 0..3 {
                let ps_p = psi[slot_p];
                for beta in 0..3 {
                    let k = 3 * atoms[slot_p] + beta;
                    let mut dw = [[T::zero(); 3]; 3];
                    let mut dot_r = [T::zero(); 3];
                    for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                        if sa == slot_p {
                            dw[e][beta] += ps_p;
                        }
                        if sb == slot_p {
                            dw[e][beta] -= ps_p;
                        }
                        dot_r[e] = dw[e][beta] * triple.units[e][beta];
                    }
                    let dot_frad = dot_r[0] * triple.radial_1[0]
                        + dot_r[1] * triple.radial_1[1]
                        + dot_r[2] * triple.radial_1[2];

                    for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                        let d_rad_e = dot_r[0] * triple.radial_2[e][0]
                            + dot_r[1] * triple.radial_2[e][1]
                            + dot_r[2] * triple.radial_2[e][2];
                        let dot_p = d_rad_e * triple.c9_val;
                        let lat = triple.radial_1[e] * triple.c9_val / triple.distances[e];
                        let u = triple.units[e];
                        let dg0 = dot_p * u[0] + (dw[e][0] - dot_r[e] * u[0]) * lat;
                        let dg1 = dot_p * u[1] + (dw[e][1] - dot_r[e] * u[1]) * lat;
                        let dg2 = dot_p * u[2] + (dw[e][2] - dot_r[e] * u[2]) * lat;

                        let ca = psi_conj[sa];
                        let cb = psi_conj[sb];
                        let aa = atoms[sa];
                        let ab = atoms[sb];
                        out_r[(3 * aa) * dof + k] += ca * dg0;
                        out_r[(3 * aa + 1) * dof + k] += ca * dg1;
                        out_r[(3 * aa + 2) * dof + k] += ca * dg2;
                        out_r[(3 * ab) * dof + k] -= cb * dg0;
                        out_r[(3 * ab + 1) * dof + k] -= cb * dg1;
                        out_r[(3 * ab + 2) * dof + k] -= cb * dg2;
                    }
                    for s in 0..3 {
                        out_cn[atoms[s] * dof + k] += psi_conj[s] * (dot_frad * triple.c9_1[s]);
                    }
                }
            }

            // CN-coupled blocks (no column loop).
            for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                let ca = psi_conj[sa];
                let cb = psi_conj[sb];
                let aa = atoms[sa];
                let ab = atoms[sb];
                let u = triple.units[e];
                let r1 = triple.radial_1[e];
                for t in 0..3 {
                    let coeff = r1 * triple.c9_1[t];
                    let ca_pt = ca * psi[t];
                    let cb_pt = cb * psi[t];
                    let at = atoms[t];
                    for alpha in 0..3 {
                        let c_alpha = coeff * u[alpha];
                        j_rc[(3 * aa + alpha) * nat + at] += ca_pt * c_alpha;
                        j_rc[(3 * ab + alpha) * nat + at] -= cb_pt * c_alpha;
                    }
                }
            }
            for s in 0..3 {
                let cs = psi_conj[s];
                let r_s = atoms[s] * nat;
                for t in 0..3 {
                    h_cc[r_s + atoms[t]] +=
                        (cs * psi[t]) * (triple.radial_val * triple.c9_2[s][t]);
                }
            }
        }

        // Cache-friendly row-major sparse-outer / SIMD-inner contractions for CN & charge couplings.
        matmul_add(&mut out_r, &j_rc, &d_cn_d4, dof, nat, dof);
        matmul_add(&mut out_r, &j_rq, &d_q, dof, nat, dof);
        matmul_add(&mut out_cn, &h_cc, &d_cn_d4, nat, nat, dof);
        matmul_add(&mut out_cn, &h_cq, &d_q, nat, nat, dof);
        matmul_add(&mut out_q, &h_qc, &d_cn_d4, nat, nat, dof);
        matmul_add(&mut out_q, &h_qq, &d_q, nat, nat, dof);

        // 3. Backward D4 CN chain + CN radial curvature.
        backward_cn_edges_identity(
            &self.d4_cn_edges,
            &self.mu_d4,
            &out_cn,
            dof,
            &shift_phase,
            &mut out_r,
        );

        // 4. EEQ adjoint tangent solve: A(q) d_z = out_q - M_z(q).
        let m_z_v = apply_coulomb_first_deriv_identity(nat, &self.z0, &self.gamma_psi1, q_psi1);
        let mut rhs_z = vec![T::zero(); nat * dof];
        for idx in 0..(nat * dof) {
            rhs_z[idx] = out_q[idx] - m_z_v[idx];
        }
        let d_z = solve_eeq(&rhs_z, dof)?;

        // 5. Backward EEQ CN chain + smooth-cap second derivative + CN radial curvature.
        let mut mu_eeq0 = vec![0.0_f64; nat];
        let mut d_mu_eeq = vec![T::zero(); nat * dof];
        for i in 0..nat {
            mu_eeq0[i] = self.z0[i] * self.eeq_db1[i];
            let z_db2 = self.z0[i] * self.eeq_db2[i];
            let db1 = self.eeq_db1[i];
            let base = i * dof;
            for k in 0..dof {
                d_mu_eeq[base + k] = d_z[base + k] * db1 + d_cn_eeq[base + k] * z_db2;
            }
        }
        backward_cn_edges_identity(
            &self.eeq_cn_edges,
            &mu_eeq0,
            &d_mu_eeq,
            dof,
            &shift_phase,
            &mut out_r,
        );

        // 6. Factored EEQ Coulomb variation (O(nat^2) direct + row-major remote coupling).
        let mut gq_z_mat = vec![T::zero(); dof * nat];
        let mut gq_q_mat = vec![T::zero(); dof * nat];
        for i in 0..nat {
            let qi0 = q0[i];
            let zi0 = self.z0[i];
            let mut g_gamma_q_sum = Vector3::<f64>::zeros();
            let mut g_gamma_z_sum = Vector3::<f64>::zeros();
            let mut h_gamma_w_sum = Matrix3::<f64>::zeros();

            for b in 0..nat {
                let qb0 = q0[b];
                let zb0 = self.z0[b];
                let w0 = zi0 * qb0 + qi0 * zb0;
                let g_gamma = self.gamma_psi1[i * nat + b];
                let g_q = q_psi1[i * nat + b];
                let h_gamma = self.gamma_psi2[i * nat + b];
                let h_q = q_psi2[i * nat + b];

                g_gamma_q_sum += g_gamma * qb0;
                g_gamma_z_sum += g_gamma * zb0;
                h_gamma_w_sum += h_gamma * w0;

                for axis in 0..3 {
                    let r = 3 * i + axis;
                    gq_z_mat[r * nat + b] = g_q[axis] * zi0;
                    gq_q_mat[r * nat + b] = g_q[axis] * qi0;
                    let row_base = r * dof;
                    for beta in 0..3 {
                        out_r[row_base + 3 * b + beta] += h_q[(axis, beta)] * w0;
                    }
                }
            }

            for axis in 0..3 {
                let row_base = (3 * i + axis) * dof;
                for beta in 0..3 {
                    out_r[row_base + 3 * i + beta] -= T::from_real(h_gamma_w_sum[(axis, beta)]);
                }
                let gq_s = g_gamma_q_sum[axis];
                let gz_s = g_gamma_z_sum[axis];
                let i_base = i * dof;
                for k in 0..dof {
                    out_r[row_base + k] += d_z[i_base + k] * gq_s + d_q[i_base + k] * gz_s;
                }
            }
        }

        matmul_add(&mut out_r, &gq_z_mat, &d_q, dof, nat, dof);
        matmul_add(&mut out_r, &gq_q_mat, &d_z, dof, nat, dof);

        if out_r.iter().any(|x| !x.is_finite_scalar()) {
            return Err("nonfinite DFT-D4 analytical second-derivative response".into());
        }
        Ok(out_r)
    }

    fn apply_gamma_real(&self, v: &[f64], nrhs: usize) -> Result<Vec<f64>, String> {
        let solve_real = |rhs: &[f64], cols: usize| -> Result<Vec<f64>, String> {
            let mut out = vec![0.0_f64; self.nat * cols];
            let mut col_buf = vec![0.0_f64; self.nat];
            for k in 0..cols {
                for i in 0..self.nat {
                    col_buf[i] = rhs[i * cols + k];
                }
                let solved = self.eeq.solve_zero_sum(&col_buf).ok_or_else(|| {
                    let bad = col_buf.iter().position(|v| !v.is_finite());
                    format!(
                        "DFT-D4 EEQ tangent linear solve failed (col={k}, bad_atom={bad:?})"
                    )
                })?;
                for i in 0..self.nat {
                    out[i * cols + k] = solved[i];
                }
            }
            Ok(out)
        };
        self.apply_bloch_operator(
            [0.0; 3],
            v,
            nrhs,
            &self.gamma_psi1,
            &self.gamma_psi2,
            &solve_real,
        )
    }

    fn apply_bloch_operator<T, F>(
        &self,
        q_red: [f64; 3],
        v: &[T],
        nrhs: usize,
        q_psi1: &[Vector3<T>],
        q_psi2: &[Matrix3<T>],
        solve_eeq: &F,
    ) -> Result<Vec<T>, String>
    where
        T: ResponseScalar,
        F: Fn(&[T], usize) -> Result<Vec<T>, String>,
    {
        let nat = self.nat;
        let dof = 3 * nat;
        debug_assert_eq!(v.len(), dof * nrhs);

        let shift_phase = |s: [i32; 3]| -> T {
            let angle = -TAU
                * (q_red[0] * f64::from(s[0])
                    + q_red[1] * f64::from(s[1])
                    + q_red[2] * f64::from(s[2]));
            T::phase(angle)
        };

        // 1. Forward D4 CN tangent: d_cn_d4 = J_cn(q) * V.
        let mut d_cn_d4 = vec![T::zero(); nat * nrhs];
        forward_cn_edges(&self.d4_cn_edges, v, nrhs, &shift_phase, &mut d_cn_d4);

        // 2. Forward EEQ CN tangent & charge tangent solve: A(q) d_q = diag(db1) d_cn_eeq - M_q(q) V.
        let mut d_cn_eeq = vec![T::zero(); nat * nrhs];
        forward_cn_edges(&self.eeq_cn_edges, v, nrhs, &shift_phase, &mut d_cn_eeq);

        let q0 = self.eeq.charges();
        let m_q_v = apply_coulomb_first_deriv(nat, q0, &self.gamma_psi1, q_psi1, v, nrhs);
        let mut rhs_q = vec![T::zero(); nat * nrhs];
        for i in 0..nat {
            let db1 = self.eeq_db1[i];
            let base = i * nrhs;
            for k in 0..nrhs {
                rhs_q[base + k] = d_cn_eeq[base + k] * db1 - m_q_v[base + k];
            }
        }
        let d_q = solve_eeq(&rhs_q, nrhs)?;

        // 3. Single pass over 2-body dispersion pairs and 3-body ATM triples.
        let mut out_r = vec![T::zero(); dof * nrhs];
        let mut out_cn = vec![T::zero(); nat * nrhs];
        let mut out_q = vec![T::zero(); nat * nrhs];

        for edge in &self.pair_edges {
            let i = edge.i;
            let j = edge.j;
            let psi = shift_phase(edge.shift);
            let psi_conj = psi.conj();
            let c6 = self.c6_pairs[i * nat + j];
            let inv_r = 1.0 / edge.distance;
            let lateral_scale = c6.val * edge.f1 * inv_r;
            let u = edge.unit;

            for k in 0..nrhs {
                let dw0 = v[(3 * i) * nrhs + k] - psi * v[(3 * j) * nrhs + k];
                let dw1 = v[(3 * i + 1) * nrhs + k] - psi * v[(3 * j + 1) * nrhs + k];
                let dw2 = v[(3 * i + 2) * nrhs + k] - psi * v[(3 * j + 2) * nrhs + k];
                let dot_r = dw0 * u[0] + dw1 * u[1] + dw2 * u[2];

                let dc0 = d_cn_d4[i * nrhs + k];
                let dq0 = d_q[i * nrhs + k];
                let dc1 = psi * d_cn_d4[j * nrhs + k];
                let dq1 = psi * d_q[j * nrhs + k];

                let dot_c6 = dc0 * c6.c0 + dq0 * c6.q0 + dc1 * c6.c1 + dq1 * c6.q1;
                let dot_p = dot_r * (c6.val * edge.f2) + dot_c6 * edge.f1;

                let dg0 = dot_p * u[0] + (dw0 - dot_r * u[0]) * lateral_scale;
                let dg1 = dot_p * u[1] + (dw1 - dot_r * u[1]) * lateral_scale;
                let dg2 = dot_p * u[2] + (dw2 - dot_r * u[2]) * lateral_scale;

                out_r[(3 * i) * nrhs + k] += dg0;
                out_r[(3 * i + 1) * nrhs + k] += dg1;
                out_r[(3 * i + 2) * nrhs + k] += dg2;
                out_r[(3 * j) * nrhs + k] -= psi_conj * dg0;
                out_r[(3 * j + 1) * nrhs + k] -= psi_conj * dg1;
                out_r[(3 * j + 2) * nrhs + k] -= psi_conj * dg2;

                let dk0 = dot_r * edge.f1;
                let d_dc0 = dk0 * c6.c0
                    + (dc0 * c6.c0c0 + dq0 * c6.c0q0 + dc1 * c6.c0c1 + dq1 * c6.c0q1) * edge.f0;
                let d_dq0 = dk0 * c6.q0
                    + (dc0 * c6.c0q0 + dq0 * c6.q0q0 + dc1 * c6.q0c1 + dq1 * c6.q0q1) * edge.f0;
                let d_dc1 = dk0 * c6.c1
                    + (dc0 * c6.c0c1 + dq0 * c6.q0c1 + dc1 * c6.c1c1 + dq1 * c6.c1q1) * edge.f0;
                let d_dq1 = dk0 * c6.q1
                    + (dc0 * c6.c0q1 + dq0 * c6.q0q1 + dc1 * c6.c1q1 + dq1 * c6.q1q1) * edge.f0;

                out_cn[i * nrhs + k] += d_dc0;
                out_q[i * nrhs + k] += d_dq0;
                out_cn[j * nrhs + k] += psi_conj * d_dc1;
                out_q[j * nrhs + k] += psi_conj * d_dq1;
            }
        }

        const EDGE_SLOTS: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];
        for triple in &self.atm_triples {
            let psi = [
                T::from_real(1.0),
                shift_phase(triple.shift_j),
                shift_phase(triple.shift_k),
            ];
            let psi_conj = [psi[0].conj(), psi[1].conj(), psi[2].conj()];
            let atoms = triple.atoms;

            for k in 0..nrhs {
                let mut w = [[T::zero(); 3]; 3];
                let mut dc = [T::zero(); 3];
                for s in 0..3 {
                    let ps = psi[s];
                    let a = atoms[s];
                    w[s][0] = ps * v[(3 * a) * nrhs + k];
                    w[s][1] = ps * v[(3 * a + 1) * nrhs + k];
                    w[s][2] = ps * v[(3 * a + 2) * nrhs + k];
                    dc[s] = ps * d_cn_d4[a * nrhs + k];
                }

                let mut dw = [[T::zero(); 3]; 3];
                let mut dot_r = [T::zero(); 3];
                for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                    dw[e][0] = w[sa][0] - w[sb][0];
                    dw[e][1] = w[sa][1] - w[sb][1];
                    dw[e][2] = w[sa][2] - w[sb][2];
                    let u = triple.units[e];
                    dot_r[e] = dw[e][0] * u[0] + dw[e][1] * u[1] + dw[e][2] * u[2];
                }

                let dot_frad = dot_r[0] * triple.radial_1[0]
                    + dot_r[1] * triple.radial_1[1]
                    + dot_r[2] * triple.radial_1[2];
                let dot_c9 =
                    dc[0] * triple.c9_1[0] + dc[1] * triple.c9_1[1] + dc[2] * triple.c9_1[2];

                for (e, &(sa, sb)) in EDGE_SLOTS.iter().enumerate() {
                    let d_rad_e = dot_r[0] * triple.radial_2[e][0]
                        + dot_r[1] * triple.radial_2[e][1]
                        + dot_r[2] * triple.radial_2[e][2];
                    let dot_p = d_rad_e * triple.c9_val + dot_c9 * triple.radial_1[e];
                    let lat = triple.radial_1[e] * triple.c9_val / triple.distances[e];
                    let u = triple.units[e];
                    let dg0 = dot_p * u[0] + (dw[e][0] - dot_r[e] * u[0]) * lat;
                    let dg1 = dot_p * u[1] + (dw[e][1] - dot_r[e] * u[1]) * lat;
                    let dg2 = dot_p * u[2] + (dw[e][2] - dot_r[e] * u[2]) * lat;

                    let ca = psi_conj[sa];
                    let cb = psi_conj[sb];
                    let aa = atoms[sa];
                    let ab = atoms[sb];
                    out_r[(3 * aa) * nrhs + k] += ca * dg0;
                    out_r[(3 * aa + 1) * nrhs + k] += ca * dg1;
                    out_r[(3 * aa + 2) * nrhs + k] += ca * dg2;
                    out_r[(3 * ab) * nrhs + k] -= cb * dg0;
                    out_r[(3 * ab + 1) * nrhs + k] -= cb * dg1;
                    out_r[(3 * ab + 2) * nrhs + k] -= cb * dg2;
                }

                for s in 0..3 {
                    let d_c9_s = dc[0] * triple.c9_2[s][0]
                        + dc[1] * triple.c9_2[s][1]
                        + dc[2] * triple.c9_2[s][2];
                    let dot_ds = dot_frad * triple.c9_1[s] + d_c9_s * triple.radial_val;
                    out_cn[atoms[s] * nrhs + k] += psi_conj[s] * dot_ds;
                }
            }
        }

        // 4. Backward D4 CN chain + CN radial curvature.
        backward_cn_edges(
            &self.d4_cn_edges,
            &self.mu_d4,
            &out_cn,
            v,
            nrhs,
            &shift_phase,
            &mut out_r,
        );

        // 5. EEQ adjoint tangent solve: A(q) d_z = out_q - M_z(q) V.
        let m_z_v = apply_coulomb_first_deriv(nat, &self.z0, &self.gamma_psi1, q_psi1, v, nrhs);
        let mut rhs_z = vec![T::zero(); nat * nrhs];
        for idx in 0..(nat * nrhs) {
            rhs_z[idx] = out_q[idx] - m_z_v[idx];
        }
        let d_z = solve_eeq(&rhs_z, nrhs)?;

        // 6. Backward EEQ CN chain + smooth-cap second derivative + CN radial curvature.
        let mut mu_eeq0 = vec![0.0_f64; nat];
        let mut d_mu_eeq = vec![T::zero(); nat * nrhs];
        for i in 0..nat {
            mu_eeq0[i] = self.z0[i] * self.eeq_db1[i];
            let z_db2 = self.z0[i] * self.eeq_db2[i];
            let db1 = self.eeq_db1[i];
            let base = i * nrhs;
            for k in 0..nrhs {
                d_mu_eeq[base + k] = d_z[base + k] * db1 + d_cn_eeq[base + k] * z_db2;
            }
        }
        backward_cn_edges(
            &self.eeq_cn_edges,
            &mu_eeq0,
            &d_mu_eeq,
            v,
            nrhs,
            &shift_phase,
            &mut out_r,
        );

        // 7. EEQ Coulomb variation (charge-adjoint variations + second derivative of Coulomb kernel).
        for i in 0..nat {
            let qi0 = q0[i];
            let zi0 = self.z0[i];
            for b in 0..nat {
                let qb0 = q0[b];
                let zb0 = self.z0[b];
                let w0 = zi0 * qb0 + qi0 * zb0;
                let g_gamma = self.gamma_psi1[i * nat + b];
                let g_q = q_psi1[i * nat + b];
                let h_gamma = self.gamma_psi2[i * nat + b];
                let h_q = q_psi2[i * nat + b];

                for k in 0..nrhs {
                    let dzi = d_z[i * nrhs + k];
                    let dqi = d_q[i * nrhs + k];
                    let dzb = d_z[b * nrhs + k];
                    let dqb = d_q[b * nrhs + k];

                    let w_local = dzi * qb0 + dqi * zb0;
                    let w_remote = dqb * zi0 + dzb * qi0;

                    let ui0 = v[(3 * i) * nrhs + k];
                    let ui1 = v[(3 * i + 1) * nrhs + k];
                    let ui2 = v[(3 * i + 2) * nrhs + k];
                    let ub0 = v[(3 * b) * nrhs + k];
                    let ub1 = v[(3 * b + 1) * nrhs + k];
                    let ub2 = v[(3 * b + 2) * nrhs + k];

                    for axis in 0..3 {
                        let h_ub =
                            h_q[(axis, 0)] * ub0 + h_q[(axis, 1)] * ub1 + h_q[(axis, 2)] * ub2;
                        let h_ui = ui0 * h_gamma[(axis, 0)]
                            + ui1 * h_gamma[(axis, 1)]
                            + ui2 * h_gamma[(axis, 2)];
                        out_r[(3 * i + axis) * nrhs + k] +=
                            w_local * g_gamma[axis] + g_q[axis] * w_remote + (h_ub - h_ui) * w0;
                    }
                }
            }
        }

        if out_r.iter().any(|x| !x.is_finite_scalar()) {
            return Err("nonfinite DFT-D4 analytical second-derivative response".into());
        }
        Ok(out_r)
    }
}

fn matmul_add<T: ResponseScalar>(
    out: &mut [T],
    a: &[T],
    b: &[T],
    m: usize,
    k_dim: usize,
    n: usize,
) {
    let zero = T::zero();
    for r in 0..m {
        let out_row = &mut out[r * n..(r + 1) * n];
        let a_row = &a[r * k_dim..(r + 1) * k_dim];
        for (p, &a_rp) in a_row.iter().enumerate() {
            if a_rp == zero {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for (dst, &b_pc) in out_row.iter_mut().zip(b_row.iter()) {
                *dst += a_rp * b_pc;
            }
        }
    }
}

fn forward_cn_edges_identity<T: ResponseScalar>(
    edges: &[RadialEdge],
    dof: usize,
    shift_phase: &impl Fn([i32; 3]) -> T,
    d_cn: &mut [T],
) {
    for edge in edges {
        let i = edge.i;
        let j = edge.j;
        let psi = shift_phase(edge.shift);
        let psi_conj = psi.conj();
        let u = edge.unit;
        let f1 = edge.f1;
        for alpha in 0..3 {
            let dc_i = T::from_real(f1 * u[alpha]);
            let ki = 3 * i + alpha;
            d_cn[i * dof + ki] += dc_i;
            d_cn[j * dof + ki] += psi_conj * dc_i;

            let dc_j = -psi * (f1 * u[alpha]);
            let kj = 3 * j + alpha;
            d_cn[i * dof + kj] += dc_j;
            d_cn[j * dof + kj] += psi_conj * dc_j;
        }
    }
}

fn backward_cn_edges_identity<T: ResponseScalar>(
    edges: &[RadialEdge],
    mu0: &[f64],
    d_mu: &[T],
    dof: usize,
    shift_phase: &impl Fn([i32; 3]) -> T,
    out_r: &mut [T],
) {
    for edge in edges {
        let i = edge.i;
        let j = edge.j;
        let psi = shift_phase(edge.shift);
        let psi_conj = psi.conj();
        let u = edge.unit;
        let mu_sum = mu0[i] + mu0[j];
        let lat = mu_sum * edge.f1 / edge.distance;
        let rad2 = mu_sum * edge.f2;

        // Direct coordinate curvature touches only 6 columns (3*i..+3 and 3*j..+3).
        for &(col_atom, mult) in &[(i, T::from_real(1.0)), (j, -psi)] {
            for beta in 0..3 {
                let k = 3 * col_atom + beta;
                let dot_r = mult * u[beta];
                let dot_p_r = dot_r * rad2;
                for alpha in 0..3 {
                    let dw_alpha = if alpha == beta { mult } else { T::zero() };
                    let dg = dot_p_r * u[alpha] + (dw_alpha - dot_r * u[alpha]) * lat;
                    out_r[(3 * i + alpha) * dof + k] += dg;
                    out_r[(3 * j + alpha) * dof + k] -= psi_conj * dg;
                }
            }
        }

        // CN-chain gradient scatter across all columns k.
        let i_mu = i * dof;
        let j_mu = j * dof;
        let f1_u = [edge.f1 * u[0], edge.f1 * u[1], edge.f1 * u[2]];
        for k in 0..dof {
            let dot_mu = d_mu[i_mu + k] + psi * d_mu[j_mu + k];
            let dg0 = dot_mu * f1_u[0];
            let dg1 = dot_mu * f1_u[1];
            let dg2 = dot_mu * f1_u[2];
            out_r[(3 * i) * dof + k] += dg0;
            out_r[(3 * i + 1) * dof + k] += dg1;
            out_r[(3 * i + 2) * dof + k] += dg2;
            out_r[(3 * j) * dof + k] -= psi_conj * dg0;
            out_r[(3 * j + 1) * dof + k] -= psi_conj * dg1;
            out_r[(3 * j + 2) * dof + k] -= psi_conj * dg2;
        }
    }
}

fn apply_coulomb_first_deriv_identity<T: ResponseScalar>(
    nat: usize,
    y: &[f64],
    gamma_psi1: &[Vector3<f64>],
    q_psi1: &[Vector3<T>],
) -> Vec<T> {
    let dof = 3 * nat;
    let mut out = vec![T::zero(); nat * dof];
    for i in 0..nat {
        let mut local_sum = Vector3::<f64>::zeros();
        let row_out = i * dof;
        for b in 0..nat {
            let yb = y[b];
            if yb == 0.0 {
                continue;
            }
            local_sum += gamma_psi1[i * nat + b] * yb;
            let gq = q_psi1[i * nat + b];
            out[row_out + 3 * b] += gq[0] * yb;
            out[row_out + 3 * b + 1] += gq[1] * yb;
            out[row_out + 3 * b + 2] += gq[2] * yb;
        }
        out[row_out + 3 * i] -= T::from_real(local_sum[0]);
        out[row_out + 3 * i + 1] -= T::from_real(local_sum[1]);
        out[row_out + 3 * i + 2] -= T::from_real(local_sum[2]);
    }
    out
}

fn forward_cn_edges<T: ResponseScalar>(
    edges: &[RadialEdge],
    v: &[T],
    nrhs: usize,
    shift_phase: &impl Fn([i32; 3]) -> T,
    d_cn: &mut [T],
) {
    for edge in edges {
        let i = edge.i;
        let j = edge.j;
        let psi = shift_phase(edge.shift);
        let psi_conj = psi.conj();
        let u = edge.unit;
        let f1 = edge.f1;
        for k in 0..nrhs {
            let dw0 = v[(3 * i) * nrhs + k] - psi * v[(3 * j) * nrhs + k];
            let dw1 = v[(3 * i + 1) * nrhs + k] - psi * v[(3 * j + 1) * nrhs + k];
            let dw2 = v[(3 * i + 2) * nrhs + k] - psi * v[(3 * j + 2) * nrhs + k];
            let dc = (dw0 * u[0] + dw1 * u[1] + dw2 * u[2]) * f1;
            d_cn[i * nrhs + k] += dc;
            d_cn[j * nrhs + k] += psi_conj * dc;
        }
    }
}

fn backward_cn_edges<T: ResponseScalar>(
    edges: &[RadialEdge],
    mu0: &[f64],
    d_mu: &[T],
    v: &[T],
    nrhs: usize,
    shift_phase: &impl Fn([i32; 3]) -> T,
    out_r: &mut [T],
) {
    for edge in edges {
        let i = edge.i;
        let j = edge.j;
        let psi = shift_phase(edge.shift);
        let psi_conj = psi.conj();
        let u = edge.unit;
        let mu_sum = mu0[i] + mu0[j];
        let lat = mu_sum * edge.f1 / edge.distance;
        let rad2 = mu_sum * edge.f2;
        for k in 0..nrhs {
            let dw0 = v[(3 * i) * nrhs + k] - psi * v[(3 * j) * nrhs + k];
            let dw1 = v[(3 * i + 1) * nrhs + k] - psi * v[(3 * j + 1) * nrhs + k];
            let dw2 = v[(3 * i + 2) * nrhs + k] - psi * v[(3 * j + 2) * nrhs + k];
            let dot_r = dw0 * u[0] + dw1 * u[1] + dw2 * u[2];
            let dot_mu = d_mu[i * nrhs + k] + psi * d_mu[j * nrhs + k];
            let dot_p = dot_r * rad2 + dot_mu * edge.f1;

            let dg0 = dot_p * u[0] + (dw0 - dot_r * u[0]) * lat;
            let dg1 = dot_p * u[1] + (dw1 - dot_r * u[1]) * lat;
            let dg2 = dot_p * u[2] + (dw2 - dot_r * u[2]) * lat;

            out_r[(3 * i) * nrhs + k] += dg0;
            out_r[(3 * i + 1) * nrhs + k] += dg1;
            out_r[(3 * i + 2) * nrhs + k] += dg2;
            out_r[(3 * j) * nrhs + k] -= psi_conj * dg0;
            out_r[(3 * j + 1) * nrhs + k] -= psi_conj * dg1;
            out_r[(3 * j + 2) * nrhs + k] -= psi_conj * dg2;
        }
    }
}

fn apply_coulomb_first_deriv<T: ResponseScalar>(
    nat: usize,
    y: &[f64],
    gamma_psi1: &[Vector3<f64>],
    q_psi1: &[Vector3<T>],
    v: &[T],
    nrhs: usize,
) -> Vec<T> {
    let mut out = vec![T::zero(); nat * nrhs];
    for i in 0..nat {
        for b in 0..nat {
            let yb = y[b];
            if yb == 0.0 {
                continue;
            }
            let g0 = gamma_psi1[i * nat + b];
            let gq = q_psi1[i * nat + b];
            for k in 0..nrhs {
                let ui0 = v[(3 * i) * nrhs + k];
                let ui1 = v[(3 * i + 1) * nrhs + k];
                let ui2 = v[(3 * i + 2) * nrhs + k];
                let ub0 = v[(3 * b) * nrhs + k];
                let ub1 = v[(3 * b + 1) * nrhs + k];
                let ub2 = v[(3 * b + 2) * nrhs + k];

                let remote = gq[0] * ub0 + gq[1] * ub1 + gq[2] * ub2;
                let local = ui0 * g0[0] + ui1 * g0[1] + ui2 * g0[2];
                out[i * nrhs + k] += (remote - local) * yb;
            }
        }
    }
    out
}

#[inline]
fn radial_tensor(
    vector: Vector3<f64>,
    dist: f64,
    f1: f64,
    f2: f64,
) -> (Vector3<f64>, Matrix3<f64>) {
    let u = vector / dist;
    let g = u * f1;
    let slope = f1 / dist;
    let diff = f2 - slope;
    let h = Matrix3::identity() * slope + (u * u.transpose()) * diff;
    (g, h)
}

fn build_gamma_coulomb_tables(
    canonical: &Structure,
    eeq: &Eeq2019State,
) -> Result<(Vec<Vector3<f64>>, Vec<Matrix3<f64>>), String> {
    let nat = canonical.natoms;
    let mut psi1 = vec![Vector3::zeros(); nat * nat];
    let mut psi2 = vec![Matrix3::zeros(); nat * nat];

    if canonical.periodic == PeriodicBoundary::None {
        for i in 0..nat {
            let ri = get_eeq_rad(canonical.elements[i].atomic_number());
            for b in 0..i {
                let rb = get_eeq_rad(canonical.elements[b].atomic_number());
                let vec_ib = canonical.positions[b] - canonical.positions[i];
                let dist = vec_ib.norm();
                if dist < 1.0e-10 {
                    continue;
                }
                let gamma = 1.0 / (ri * ri + rb * rb).sqrt();
                let r_hd = hd_var(dist);
                let val = (r_hd * gamma).erf() / r_hd;
                let (g, h) = radial_tensor(vec_ib, dist, val.x, val.xy);
                psi1[i * nat + b] = g;
                psi1[b * nat + i] = -g;
                psi2[i * nat + b] = h;
                psi2[b * nat + i] = h;
            }
        }
        return Ok((psi1, psi2));
    }

    let ewald = eeq
        .ewald_ref()
        .ok_or_else(|| "missing 3D Ewald state for periodic DFT-D4".to_string())?;
    let alpha = ewald.alpha;
    let volume = ewald.cell.determinant().abs();
    let tail = (-1.0e-15_f64.ln()).sqrt();
    let reciprocal = ewald.inverse.transpose() * TAU;
    let rec_radius = 2.0 * alpha * tail;
    let g_vectors: Vec<(Vector3<f64>, f64)> = periodic::translations(&reciprocal, rec_radius)
        .ok_or_else(|| "failed to enumerate periodic EEQ reciprocal lattice".to_string())?
        .into_iter()
        .filter_map(|g| {
            let sq = g.norm_squared();
            let pos_half = g.x > 0.0 || (g.x == 0.0 && (g.y > 0.0 || (g.y == 0.0 && g.z > 0.0)));
            (sq > 1.0e-20 && sq <= rec_radius * rec_radius && pos_half).then(|| {
                (
                    g,
                    8.0 * PI / volume * (-sq / (4.0 * alpha * alpha)).exp() / sq,
                )
            })
        })
        .collect();

    // Precompute per-atom reciprocal structure factors exp(i G . r_i) in O(N_G * nat)
    // so the O(nat^2 * N_G) pair summation uses pure FMA arithmetic with zero trig calls.
    let n_g = g_vectors.len();
    let mut sf_sin = vec![0.0_f64; n_g * nat];
    let mut sf_cos = vec![0.0_f64; n_g * nat];
    for (m, &(g_vec, _)) in g_vectors.iter().enumerate() {
        let base = m * nat;
        for i in 0..nat {
            let (s, c) = g_vec.dot(&canonical.positions[i].coords).sin_cos();
            sf_sin[base + i] = s;
            sf_cos[base + i] = c;
        }
    }

    for i in 0..nat {
        for b in 0..=i {
            let disp = canonical.positions[b] - canonical.positions[i];
            let gamma = 1.0 / (ewald.radii[i].powi(2) + ewald.radii[b].powi(2)).sqrt();
            let mut g_acc = Vector3::zeros();
            let mut h_acc = Matrix3::zeros();
            periodic::visit_direct_images_indexed(ewald, disp, |_, vec_img, r| {
                let r_hd = hd_var(r);
                let val = (hd_erfc(r_hd * alpha) - hd_erfc(r_hd * gamma)) / r_hd;
                let (g, h) = radial_tensor(vec_img, r, val.x, val.xy);
                g_acc += g;
                h_acc += h;
            })
            .ok_or_else(|| "failed to enumerate periodic EEQ direct Ewald images".to_string())?;

            for (m, &(g_vec, weight)) in g_vectors.iter().enumerate() {
                let base = m * nat;
                let si = sf_sin[base + i];
                let ci = sf_cos[base + i];
                let sb = sf_sin[base + b];
                let cb = sf_cos[base + b];
                // disp = r_b - r_i => sin(G.(r_b - r_i)) and cos(G.(r_b - r_i)).
                let s = sb * ci - cb * si;
                let c = cb * ci + sb * si;
                g_acc -= g_vec * (weight * s);
                h_acc -= (g_vec * g_vec.transpose()) * (weight * c);
            }

            psi1[i * nat + b] = g_acc;
            psi2[i * nat + b] = h_acc;
            if i != b {
                psi1[b * nat + i] = -g_acc;
                psi2[b * nat + i] = h_acc;
            }
        }
    }

    Ok((psi1, psi2))
}

#[allow(clippy::type_complexity)]
fn build_bloch_coulomb_tables(
    canonical: &Structure,
    eeq: &Eeq2019State,
    q_red: [f64; 3],
) -> Result<
    (
        Vec<Complex<f64>>,
        Vec<Vector3<Complex<f64>>>,
        Vec<Matrix3<Complex<f64>>>,
    ),
    String,
> {
    let nat = canonical.natoms;
    let ewald = eeq
        .ewald_ref()
        .ok_or_else(|| "missing 3D Ewald state for periodic Bloch DFT-D4".to_string())?;
    let alpha = ewald.alpha;
    let volume = ewald.cell.determinant().abs();
    let tail = (-1.0e-15_f64.ln()).sqrt();
    let reciprocal = ewald.inverse.transpose() * TAU;
    let k_q = reciprocal * Vector3::new(q_red[0], q_red[1], q_red[2]);
    let rec_radius = 2.0 * alpha * tail;
    let rec_radius2 = rec_radius * rec_radius;

    // Include k_q.norm() padding so every ||G + k_q|| <= rec_radius is visited.
    let k_terms: Vec<(Vector3<f64>, f64)> =
        periodic::translations(&reciprocal, rec_radius + k_q.norm())
            .ok_or_else(|| "failed to enumerate periodic Bloch reciprocal lattice".to_string())?
            .into_iter()
            .filter_map(|g| {
                let k_vec = g + k_q;
                let sq = k_vec.norm_squared();
                (sq > 1.0e-20 && sq <= rec_radius2).then(|| {
                    (
                        k_vec,
                        4.0 * PI / volume * (-sq / (4.0 * alpha * alpha)).exp() / sq,
                    )
                })
            })
            .collect();

    let n_k = k_terms.len();
    let mut sf_sin = vec![0.0_f64; n_k * nat];
    let mut sf_cos = vec![0.0_f64; n_k * nat];
    for (m, &(k_vec, _)) in k_terms.iter().enumerate() {
        let base = m * nat;
        for i in 0..nat {
            let (s, c) = k_vec.dot(&canonical.positions[i].coords).sin_cos();
            sf_sin[base + i] = s;
            sf_cos[base + i] = c;
        }
    }

    let mut psi0 = vec![Complex::new(0.0, 0.0); nat * nat];
    let mut psi1 = vec![Vector3::from_element(Complex::new(0.0, 0.0)); nat * nat];
    let mut psi2 = vec![Matrix3::from_element(Complex::new(0.0, 0.0)); nat * nat];

    for i in 0..nat {
        for b in 0..=i {
            let disp = canonical.positions[b] - canonical.positions[i];
            let gamma = 1.0 / (ewald.radii[i].powi(2) + ewald.radii[b].powi(2)).sqrt();
            let mut p0 = Complex::new(0.0, 0.0);
            let mut p1 = Vector3::from_element(Complex::new(0.0, 0.0));
            let mut p2 = Matrix3::from_element(Complex::new(0.0, 0.0));

            periodic::visit_direct_images_indexed(ewald, disp, |shift, vec_img, r| {
                let angle = -TAU
                    * (q_red[0] * f64::from(shift[0])
                        + q_red[1] * f64::from(shift[1])
                        + q_red[2] * f64::from(shift[2]));
                let phase = Complex::<f64>::phase(angle);
                let r_hd = hd_var(r);
                let val = (hd_erfc(r_hd * alpha) - hd_erfc(r_hd * gamma)) / r_hd;
                let (g, h) = radial_tensor(vec_img, r, val.x, val.xy);
                p0 += phase * val.value;
                for a in 0..3 {
                    p1[a] += phase * g[a];
                    for c in 0..3 {
                        p2[(a, c)] += phase * h[(a, c)];
                    }
                }
            })
            .ok_or_else(|| "failed to enumerate periodic Bloch direct Ewald images".to_string())?;

            for (m, &(k_vec, weight)) in k_terms.iter().enumerate() {
                let base = m * nat;
                let si = sf_sin[base + i];
                let ci = sf_cos[base + i];
                let sb = sf_sin[base + b];
                let cb = sf_cos[base + b];
                let s = sb * ci - cb * si;
                let c = cb * ci + sb * si;
                let zeta = Complex::new(weight * c, weight * s);
                let i_zeta = Complex::new(-zeta.im, zeta.re);
                p0 += zeta;
                for a in 0..3 {
                    p1[a] += i_zeta * k_vec[a];
                    for col in 0..3 {
                        p2[(a, col)] -= zeta * (k_vec[a] * k_vec[col]);
                    }
                }
            }

            if i == b {
                let self_term = get_eeq_eta(canonical.elements[i].atomic_number())
                    + SQRT_2_OVER_PI / ewald.radii[i]
                    - 2.0 * alpha / PI.sqrt();
                p0 += Complex::new(self_term, 0.0);
            }

            psi0[i * nat + b] = p0;
            psi1[i * nat + b] = p1;
            psi2[i * nat + b] = p2;
            if i != b {
                psi0[b * nat + i] = p0.conj();
                psi1[b * nat + i] = p1.map(|z| -z.conj());
                psi2[b * nat + i] = p2.map(|z| z.conj());
            }
        }
    }

    Ok((psi0, psi1, psi2))
}

/// Compute the analytical Cartesian Hessian `(natoms, natoms, 3, 3)` in Hartree/Bohr²
/// for standard EEQ2019-D4(BJ)-ATM dispersion.
pub fn compute_d4_hessian(
    structure: &Structure,
    damping: RationalDampingParameters,
    cutoff: RealspaceCutoff,
    cutoff_widths: [f64; 2],
) -> Result<Array4<f64>, String> {
    D4AnalyticalHessian::new(structure, damping, cutoff, cutoff_widths)?.hessian()
}

/// Apply the analytical Cartesian Hessian to one `(natoms, 3)` displacement vector.
pub fn compute_d4_hessian_vector(
    structure: &Structure,
    damping: RationalDampingParameters,
    cutoff: RealspaceCutoff,
    cutoff_widths: [f64; 2],
    direction: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    D4AnalyticalHessian::new(structure, damping, cutoff, cutoff_widths)?.hessian_vector(direction)
}

/// Apply the analytical Cartesian Hessian to `nrhs` row directions `(nrhs, 3 * natoms)`.
pub fn compute_d4_hessian_block(
    structure: &Structure,
    damping: RationalDampingParameters,
    cutoff: RealspaceCutoff,
    cutoff_widths: [f64; 2],
    directions: &Array2<f64>,
) -> Result<Array2<f64>, String> {
    D4AnalyticalHessian::new(structure, damping, cutoff, cutoff_widths)?.hessian_block(directions)
}

/// Compute the analytical primitive-cell Bloch force-constant matrix `(3 * natoms, 3 * natoms)`
/// in Hartree/Bohr² at fractional wavevector `q_fractional`.
pub fn compute_d4_force_matrix_at_q(
    structure: &Structure,
    damping: RationalDampingParameters,
    cutoff: RealspaceCutoff,
    cutoff_widths: [f64; 2],
    q_fractional: [f64; 3],
) -> Result<Array2<Complex<f64>>, String> {
    D4AnalyticalHessian::new(structure, damping, cutoff, cutoff_widths)?
        .force_matrix_at_q(q_fractional)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mctc::io::{Element, Lattice};
    use nalgebra::Point3;

    fn pbe_damping(atm: bool) -> RationalDampingParameters {
        let mut d = RationalDampingParameters::new(1.0, 0.95948085, 1.0, 0.38574991, 4.80688534);
        if !atm {
            d.s9 = 0.0;
        }
        d
    }

    fn standard_cutoff() -> RealspaceCutoff {
        RealspaceCutoff {
            disp2: 50.0,
            disp3: 25.0,
            cn: 30.0,
        }
    }

    fn fd_hessian_from_analytical_gradient(
        structure: &Structure,
        damping: RationalDampingParameters,
        cutoff: RealspaceCutoff,
        widths: [f64; 2],
        step: f64,
    ) -> Array4<f64> {
        let nat = structure.natoms;
        let mut fd = Array4::<f64>::zeros((nat, nat, 3, 3));
        for b in 0..nat {
            for beta in 0..3 {
                let mut plus = structure.clone();
                let mut minus = structure.clone();
                plus.positions[b][beta] += step;
                minus.positions[b][beta] -= step;
                let gp = D4AnalyticalHessian::new(&plus, damping, cutoff, widths)
                    .unwrap()
                    .gradient()
                    .clone();
                let gm = D4AnalyticalHessian::new(&minus, damping, cutoff, widths)
                    .unwrap()
                    .gradient()
                    .clone();
                for a in 0..nat {
                    for alpha in 0..3 {
                        fd[[a, b, alpha, beta]] = (gp[[a, alpha]] - gm[[a, alpha]]) / (2.0 * step);
                    }
                }
            }
        }
        fd
    }

    #[test]
    fn molecular_d4_atm_hessian_and_block_match_central_fd() {
        // Charged, asymmetric heteronuclear 4-atom molecule exercising CN, EEQ, BJ, smooth switch, and ATM.
        let mut mol = Structure::new(
            vec![
                Element::Oxygen,
                Element::Carbon,
                Element::Nitrogen,
                Element::Hydrogen,
            ],
            vec![
                Point3::new(0.0, 0.1, -0.2),
                Point3::new(2.35, -0.15, 0.1),
                Point3::new(4.55, 0.4, -0.25),
                Point3::new(-1.75, 0.85, 0.45),
            ],
        )
        .unwrap();
        mol.total_charge = -0.35;

        let damping = pbe_damping(true);
        let cutoff = RealspaceCutoff {
            disp2: 12.0,
            disp3: 9.0,
            cn: 10.0,
        };
        let widths = [2.5, 2.0];
        let eval = D4AnalyticalHessian::new(&mol, damping, cutoff, widths).unwrap();

        // Check analytical gradient against energy FD first.
        let step_e = 1.0e-5;
        for a in 0..mol.natoms {
            for alpha in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                plus.positions[a][alpha] += step_e;
                minus.positions[a][alpha] -= step_e;
                let ep = D4AnalyticalHessian::new(&plus, damping, cutoff, widths)
                    .unwrap()
                    .energy();
                let em = D4AnalyticalHessian::new(&minus, damping, cutoff, widths)
                    .unwrap()
                    .energy();
                let fd_g = (ep - em) / (2.0 * step_e);
                assert!(
                    (eval.gradient()[[a, alpha]] - fd_g).abs() < 1.0e-9,
                    "gradient mismatch at ({a}, {alpha}): analytic={} fd={fd_g}",
                    eval.gradient()[[a, alpha]]
                );
            }
        }

        let analytic = eval.hessian().unwrap();
        let fd = fd_hessian_from_analytical_gradient(&mol, damping, cutoff, widths, 1.0e-5);
        let mut max_diff = 0.0_f64;
        for ((idx, &val), &ref_val) in analytic.indexed_iter().zip(fd.iter()) {
            max_diff = max_diff.max((val - ref_val).abs());
            assert!(
                (val - ref_val).abs() < 1.0e-8,
                "molecular Hessian mismatch at {idx:?}: analytic={val} fd={ref_val}"
            );
        }
        assert!(
            max_diff < 1.0e-8,
            "max molecular Hessian diff = {max_diff:e}"
        );

        // Verify hessian_vector and hessian_block match dense Hessian contraction to machine precision.
        let dof = 3 * mol.natoms;
        let dirs = Array2::from_shape_fn((2, dof), |(r, c)| {
            ((r * 13 + c * 7 + 3) as f64 * 0.37).sin()
        });
        let block = eval.hessian_block(&dirs).unwrap();
        for r in 0..2 {
            let dir_nx3 = Array2::from_shape_fn((mol.natoms, 3), |(i, a)| dirs[[r, 3 * i + a]]);
            let single = eval.hessian_vector(&dir_nx3).unwrap();
            for a in 0..mol.natoms {
                for alpha in 0..3 {
                    let mut expected = 0.0;
                    for b in 0..mol.natoms {
                        for beta in 0..3 {
                            expected += analytic[[a, b, alpha, beta]] * dir_nx3[[b, beta]];
                        }
                    }
                    assert!((single[[a, alpha]] - expected).abs() < 1.0e-13);
                    assert!((block[[r, 3 * a + alpha]] - expected).abs() < 1.0e-13);
                }
            }
        }
    }

    #[test]
    fn periodic_bulk_hessian_and_bloch_matrix_match_fd_and_2x2x1_supercell_folding() {
        // Skewed heteronuclear 3D periodic cell (LiF-like distorted dimer) so EEQ charges,
        // 3D Ewald direct + reciprocal K = G + k_q terms, periodic CN, pair, and ATM are all active!
        let cell = Matrix3::new(5.6, 0.4, 0.2, 0.1, 5.8, -0.3, 0.0, 0.2, 6.1);
        let prim = Structure::new(
            vec![Element::Lithium, Element::Fluorine],
            vec![Point3::new(0.2, 0.3, 0.4), Point3::new(2.9, 2.7, 3.1)],
        )
        .unwrap()
        .with_lattice(Lattice::new(cell), PeriodicBoundary::Bulk);

        let damping = pbe_damping(true);
        let cutoff = RealspaceCutoff {
            disp2: 14.0,
            disp3: 9.5,
            cn: 11.0,
        };
        let widths = [1.5, 1.5];
        let eval = D4AnalyticalHessian::new(&prim, damping, cutoff, widths).unwrap();
        let h_prim = eval.hessian().unwrap();
        let fd_prim = fd_hessian_from_analytical_gradient(&prim, damping, cutoff, widths, 1.0e-5);
        for ((idx, &val), &ref_val) in h_prim.indexed_iter().zip(fd_prim.iter()) {
            assert!(
                (val - ref_val).abs() < 1.0e-8,
                "periodic Bulk Hessian mismatch at {idx:?}: analytic={val} fd={ref_val}"
            );
        }

        // 1. q = [0, 0, 0] matches get_hessian identically.
        let phi_gamma = eval.force_matrix_at_q([0.0, 0.0, 0.0]).unwrap();
        for a in 0..prim.natoms {
            for b in 0..prim.natoms {
                for alpha in 0..3 {
                    for beta in 0..3 {
                        let z = phi_gamma[[3 * a + alpha, 3 * b + beta]];
                        assert!(z.im.abs() < 1.0e-14);
                        assert!((z.re - h_prim[[a, b, alpha, beta]]).abs() < 1.0e-13);
                    }
                }
            }
        }

        // 2. General complex q = [0.5, 0.25, 0.0] is strictly Hermitian and satisfies Phi(-q) = conj(Phi(q)).
        let q_gen = [0.5, 0.25, 0.0];
        let phi_q = eval.force_matrix_at_q(q_gen).unwrap();
        let phi_minus_q = eval
            .force_matrix_at_q([-q_gen[0], -q_gen[1], -q_gen[2]])
            .unwrap();
        let dof = 3 * prim.natoms;
        for r in 0..dof {
            for c in 0..dof {
                let herm_err = (phi_q[[r, c]] - phi_q[[c, r]].conj()).norm();
                assert!(
                    herm_err < 1.0e-13,
                    "Hermiticity error at ({r},{c}): {herm_err:e}"
                );
                let tr_err = (phi_minus_q[[r, c]] - phi_q[[r, c]].conj()).norm();
                assert!(
                    tr_err < 1.0e-13,
                    "time-reversal Phi(-q)=conj(Phi(q)) error at ({r},{c}): {tr_err:e}"
                );
            }
        }

        // 3. Build 2x2x1 supercell and verify exact Bloch folding at q = [0.5, 0.0, 0.0]
        // (and [0.0, 0.5, 0.0], [0.5, 0.5, 0.0])!
        let a_vec = cell.column(0).into_owned();
        let b_vec = cell.column(1).into_owned();
        let c_vec = cell.column(2).into_owned();
        let sc_cell = Matrix3::from_columns(&[a_vec * 2.0, b_vec * 2.0, c_vec]);
        let mut sc_elements = Vec::new();
        let mut sc_positions = Vec::new();
        let cells = [[0, 0], [1, 0], [0, 1], [1, 1]];
        for &[ix, iy] in &cells {
            let shift = a_vec * f64::from(ix) + b_vec * f64::from(iy);
            for i in 0..prim.natoms {
                sc_elements.push(prim.elements[i]);
                sc_positions.push(prim.positions[i] + shift);
            }
        }
        let supercell = Structure::new(sc_elements, sc_positions)
            .unwrap()
            .with_lattice(Lattice::new(sc_cell), PeriodicBoundary::Bulk);
        let h_sc = D4AnalyticalHessian::new(&supercell, damping, standard_cutoff(), [0.0, 0.0])
            .unwrap()
            .hessian()
            .unwrap();
        let eval_std =
            D4AnalyticalHessian::new(&prim, damping, standard_cutoff(), [0.0, 0.0]).unwrap();

        for q_test in [
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.5, 0.0],
        ] {
            let phi = eval_std.force_matrix_at_q(q_test).unwrap();
            let mut folded = Array2::<Complex<f64>>::zeros((dof, dof));
            for (cell_idx, &[ix, iy]) in cells.iter().enumerate() {
                let phase = Complex::<f64>::phase(
                    -TAU * (q_test[0] * f64::from(ix) + q_test[1] * f64::from(iy)),
                );
                for a in 0..prim.natoms {
                    for b in 0..prim.natoms {
                        let sc_b = cell_idx * prim.natoms + b;
                        for alpha in 0..3 {
                            for beta in 0..3 {
                                folded[[3 * a + alpha, 3 * b + beta]] +=
                                    phase * h_sc[[a, sc_b, alpha, beta]];
                            }
                        }
                    }
                }
            }
            let mut max_fold_err = 0.0_f64;
            for r in 0..dof {
                for c in 0..dof {
                    let err = (phi[[r, c]] - folded[[r, c]]).norm();
                    max_fold_err = max_fold_err.max(err);
                    assert!(
                        err < 1.0e-10,
                        "supercell Bloch folding mismatch at q={q_test:?} ({r},{c}): phi={} folded={} err={err:e}",
                        phi[[r, c]],
                        folded[[r, c]]
                    );
                }
            }
            assert!(max_fold_err < 1.0e-10);
        }
    }
}
