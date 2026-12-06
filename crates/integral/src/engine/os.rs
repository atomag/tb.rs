//! One-electron integrals by Obara–Saika (OS) recurrence.
//!
//! All routines here work on **primitive** Cartesian Gaussians and accumulate
//! their (coefficient-weighted) contribution into a caller-provided output
//! block. Normalization, contraction, and shell bookkeeping live in the `integral`
//! driver crate. The output block for a shell pair `(la, lb)` is row-major with
//! shape `[n_cart(la), n_cart(lb)]`, using the Cartesian component order defined
//! in [`crate::math::am`].
//!
//! ## Conventions
//!
//! A primitive is `g(r) = (x-A_x)^{lx}(y-A_y)^{ly}(z-A_z)^{lz} e^{-α|r-A|²}`
//! (no normalization). For a pair `(α, A)`, `(β, B)`:
//!
//! ```text
//!   p = α + β,   P = (αA + βB)/p,   μ = αβ/p,   K_AB = e^{-μ|A-B|²}.
//! ```
//!
//! ## Buffer sizing
//!
//! Angular momentum is capped at [`MAX_L`]. The separable 1D tables use fixed
//! stack arrays sized to the cap (strategy (a): over-allocate to the cap rather
//! than the nightly-gated `generic_const_exprs`). The nuclear-attraction path
//! uses a dense cumulative-Cartesian auxiliary ladder and a small memo table
//! for the horizontal recurrence.

pub(crate) mod grid_force;

use std::collections::HashMap;

use crate::math::am::{cart_components_ref as cart_components, cart_index, n_cart};
use crate::math::boys::{boys_array, boys_array_erf, boys_array_erfc};

/// Maximum supported angular momentum per shell for the one-electron OS engine.
/// Higher angular momentum is rejected by the public API.
pub const MAX_L: usize = 7;

/// 1D table dimension: indices `0..=MAX_L+2` (the `+2` is needed by the kinetic
/// recurrence, which reaches `j+2`).
const TBL: usize = MAX_L + 3;
const TBL_SIZE: usize = TBL * TBL;

/// Compact active 1D recurrence table, stored with the bra index contiguous as
/// in libcint's `g_stride_i = 1` overlap workspace.
struct Overlap1d {
    values: [f64; TBL_SIZE],
    i_len: usize,
    j_len: usize,
}

impl Overlap1d {
    #[inline(always)]
    fn new(i_len: usize, j_len: usize) -> Self {
        debug_assert!(i_len <= TBL && j_len <= TBL);
        Self {
            values: [0.0; TBL_SIZE],
            i_len,
            j_len,
        }
    }

    #[inline(always)]
    fn index(&self, i: usize, j: usize) -> usize {
        debug_assert!(i < self.i_len && j < self.j_len);
        j * self.i_len + i
    }

    #[inline(always)]
    fn get(&self, i: usize, j: usize) -> f64 {
        let index = self.index(i, j);
        self.values[index]
    }

    #[inline(always)]
    fn set(&mut self, i: usize, j: usize, value: f64) {
        let index = self.index(i, j);
        self.values[index] = value;
    }
}

/// Reusable libcint-shaped cache for one shell pair's primitive derivative
/// loop. Active recurrence cells are overwritten for each primitive pair.
pub(crate) struct Grad1eScratch {
    tables: [Overlap1d; 3],
}

impl Default for Grad1eScratch {
    fn default() -> Self {
        Self {
            tables: std::array::from_fn(|_| Overlap1d::new(1, 1)),
        }
    }
}

/// A 3-vector (atom center or origin), in atomic units (bohr).
pub type Vec3 = [f64; 3];

/// A single primitive Gaussian: exponent, center, and angular momentum.
#[derive(Debug, Clone, Copy)]
pub struct Prim {
    pub exp: f64,
    pub center: Vec3,
    pub l: usize,
}

impl Prim {
    /// Construct a primitive from its exponent, center, and angular momentum.
    #[must_use]
    pub fn new(exp: f64, center: Vec3, l: usize) -> Self {
        Prim { exp, center, l }
    }
}

/// Gaussian-product quantities for a primitive pair.
#[derive(Debug, Clone, Copy)]
struct Pair {
    p: f64,
    one_over_2p: f64,
    p_center: Vec3,
    mu: f64,
    ab2: f64,
}

fn make_pair(alpha: f64, a: Vec3, beta: f64, b: Vec3) -> Pair {
    let p = alpha + beta;
    let p_center = [
        (alpha * a[0] + beta * b[0]) / p,
        (alpha * a[1] + beta * b[1]) / p,
        (alpha * a[2] + beta * b[2]) / p,
    ];
    let mu = alpha * beta / p;
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    let ab2 = dx * dx + dy * dy + dz * dz;
    Pair {
        p,
        one_over_2p: 0.5 / p,
        p_center,
        mu,
        ab2,
    }
}

/// Fill the 1D overlap (and, with `e_max > 0`, multipole) table along one axis.
///
/// `table[i][j][e]` is the 1D integral `⟨ (x-A)^i | (x-O)^e | (x-B)^j ⟩` with the
/// Gaussian weight, where the multipole origin enters through `po = P - O`.
/// `e = 0` is the plain overlap factor `S_x(i,j)`. The recurrences are
///
/// ```text
///   S(i+1,j) = pa·S(i,j) + (1/2p)[ i·S(i-1,j) + j·S(i,j-1) ]
///   S(i,j+1) = pb·S(i,j) + (1/2p)[ i·S(i-1,j) + j·S(i,j-1) ]
///   M_e(i,j,e+1) = po·M(i,j,e) + (1/2p)[ i·M(i-1,j,e) + j·M(i,j-1,e) + e·M(i,j,e-1) ]
/// ```
fn overlap_1d(pair: &Pair, pa: f64, pb: f64, base: f64, i_max: usize, j_max: usize) -> Overlap1d {
    let mut s = Overlap1d::new(i_max + 1, j_max + 1);
    overlap_1d_into(&mut s, pair, pa, pb, base, i_max, j_max);
    s
}

fn overlap_1d_into(
    s: &mut Overlap1d,
    pair: &Pair,
    pa: f64,
    pb: f64,
    base: f64,
    i_max: usize,
    j_max: usize,
) {
    debug_assert!(i_max < TBL && j_max < TBL);
    s.i_len = i_max + 1;
    s.j_len = j_max + 1;
    let h = pair.one_over_2p;
    s.set(0, 0, base);
    // Build the j = 0 column by raising i.
    for i in 1..=i_max {
        let prev2 = if i >= 2 {
            (i - 1) as f64 * s.get(i - 2, 0)
        } else {
            0.0
        };
        s.set(i, 0, pa * s.get(i - 1, 0) + h * prev2);
    }
    // Raise j for every i.
    for j in 1..=j_max {
        for i in 0..=i_max {
            let from_i = if i >= 1 {
                i as f64 * s.get(i - 1, j - 1)
            } else {
                0.0
            };
            let from_j = if j >= 2 {
                (j - 1) as f64 * s.get(i, j - 2)
            } else {
                0.0
            };
            s.set(i, j, pb * s.get(i, j - 1) + h * (from_i + from_j));
        }
    }
}

/// Per-axis base overlap factor `S(0,0) = sqrt(π/p) · e^{-μ d²}` where `d` is the
/// separation along that axis.
fn overlap_bases(pair: &Pair) -> [f64; 3] {
    let pi_over_p = std::f64::consts::PI / pair.p;
    let common = pi_over_p * pi_over_p.sqrt() * (-pair.mu * pair.ab2).exp();
    [1.0, 1.0, common]
}

fn overlap_tables_into(
    tables: &mut [Overlap1d; 3],
    pair: &Pair,
    a: Vec3,
    b: Vec3,
    i_max: usize,
    j_max: usize,
) {
    debug_assert!(i_max < TBL && j_max < TBL);
    let bases = overlap_bases(pair);
    for axis in 0..3 {
        overlap_1d_into(
            &mut tables[axis],
            pair,
            pair.p_center[axis] - a[axis],
            pair.p_center[axis] - b[axis],
            bases[axis],
            i_max,
            j_max,
        );
    }
}

/// Accumulate `scale · ⟨a|b⟩` (overlap) into `out` for the shell pair.
pub fn overlap_into(a: Prim, b: Prim, scale: f64, out: &mut [f64]) {
    overlap_kinetic_into_impl::<true, false>(a, b, scale, out, &mut []);
}

/// Accumulate overlap blocks for several ket angular degrees from one recurrence.
///
/// `b.l` gives the highest ket degree in `ket_degrees`. The output stores one
/// row-major shell block for each degree, in input order.
#[cfg(test)]
pub(crate) fn overlap_ket_ladder_into(
    a: Prim,
    b: Prim,
    ket_degrees: &[usize],
    scale: f64,
    out: &mut [f64],
) {
    debug_assert!(!ket_degrees.is_empty());
    debug_assert!(ket_degrees.iter().all(|&degree| degree <= b.l));
    let pair = make_pair(a.exp, a.center, b.exp, b.center);
    let bases = overlap_bases(&pair);
    let tables: [Overlap1d; 3] = std::array::from_fn(|axis| {
        overlap_1d(
            &pair,
            pair.p_center[axis] - a.center[axis],
            pair.p_center[axis] - b.center[axis],
            bases[axis],
            a.l,
            b.l,
        )
    });
    let bra_components = cart_components(a.l);
    let expected = bra_components.len()
        * ket_degrees
            .iter()
            .map(|&degree| n_cart(degree))
            .sum::<usize>();
    debug_assert_eq!(out.len(), expected);

    let mut block_offset = 0usize;
    for &degree in ket_degrees {
        let ket_components = cart_components(degree);
        let ket_count = ket_components.len();
        for (bra_index, bra) in bra_components.iter().enumerate() {
            for (ket_index, ket) in ket_components.iter().enumerate() {
                let value = tables[0].get(bra[0], ket[0])
                    * tables[1].get(bra[1], ket[1])
                    * tables[2].get(bra[2], ket[2]);
                out[block_offset + bra_index * ket_count + ket_index] += scale * value;
            }
        }
        block_offset += bra_components.len() * ket_count;
    }
}

/// Accumulate `scale · ⟨a| -½∇² |b⟩` (kinetic energy) into `out`.
///
/// Uses the 1D kinetic factor (acting on the ket exponent `β`)
/// `T_x(i,j) = β(2j+1)S(i,j) - 2β²S(i,j+2) - ½ j(j-1)S(i,j-2)` and
/// `T = T_x S_y S_z + S_x T_y S_z + S_x S_y T_z`.
pub fn kinetic_into(a: Prim, b: Prim, scale: f64, out: &mut [f64]) {
    overlap_kinetic_into_impl::<false, true>(a, b, scale, &mut [], out);
}

/// Accumulate overlap and kinetic blocks from one primitive recurrence.
#[cfg(test)]
pub(crate) fn overlap_kinetic_into(
    a: Prim,
    b: Prim,
    scale: f64,
    overlap: &mut [f64],
    kinetic: &mut [f64],
) {
    overlap_kinetic_into_impl::<true, true>(a, b, scale, overlap, kinetic);
}

fn overlap_kinetic_into_impl<const OVERLAP: bool, const KINETIC: bool>(
    a: Prim,
    b: Prim,
    scale: f64,
    overlap: &mut [f64],
    kinetic: &mut [f64],
) {
    debug_assert!(OVERLAP || KINETIC);
    let Prim {
        exp: alpha,
        center: a,
        l: la,
    } = a;
    let Prim {
        exp: beta,
        center: b,
        l: lb,
    } = b;
    let pair = make_pair(alpha, a, beta, b);
    let bases = overlap_bases(&pair);
    let ket_limit = lb + if KINETIC { 2 } else { 0 };
    let s: [Overlap1d; 3] = [
        overlap_1d(
            &pair,
            pair.p_center[0] - a[0],
            pair.p_center[0] - b[0],
            bases[0],
            la,
            ket_limit,
        ),
        overlap_1d(
            &pair,
            pair.p_center[1] - a[1],
            pair.p_center[1] - b[1],
            bases[1],
            la,
            ket_limit,
        ),
        overlap_1d(
            &pair,
            pair.p_center[2] - a[2],
            pair.p_center[2] - b[2],
            bases[2],
            la,
            ket_limit,
        ),
    ];

    let comps_a = cart_components(la);
    let comps_b = cart_components(lb);
    let nb = n_cart(lb);
    debug_assert!(!OVERLAP || overlap.len() == comps_a.len() * nb);
    debug_assert!(!KINETIC || kinetic.len() == comps_a.len() * nb);
    for (ia, ca) in comps_a.iter().enumerate() {
        for (ib, cb) in comps_b.iter().enumerate() {
            let sx = s[0].get(ca[0], cb[0]);
            let sy = s[1].get(ca[1], cb[1]);
            let sz = s[2].get(ca[2], cb[2]);
            let index = ia * nb + ib;
            if OVERLAP {
                overlap[index] += scale * sx * sy * sz;
            }
            if KINETIC {
                let tx = kinetic_1d(&s[0], beta, ca[0], cb[0]);
                let ty = kinetic_1d(&s[1], beta, ca[1], cb[1]);
                let tz = kinetic_1d(&s[2], beta, ca[2], cb[2]);
                kinetic[index] += scale * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
            }
        }
    }
}

#[inline(always)]
fn kinetic_1d(s: &Overlap1d, beta: f64, i: usize, j: usize) -> f64 {
    beta * (2 * j + 1) as f64 * s.get(i, j)
        - 2.0 * beta * beta * s.get(i, j + 2)
        - if j >= 2 {
            0.5 * (j * (j - 1)) as f64 * s.get(i, j - 2)
        } else {
            0.0
        }
}

#[inline(always)]
fn derivative_overlap_1d(s: &Overlap1d, exponent: f64, i: usize, j: usize, bra: bool) -> f64 {
    if bra {
        2.0 * exponent * s.get(i + 1, j)
            - if i > 0 {
                i as f64 * s.get(i - 1, j)
            } else {
                0.0
            }
    } else {
        2.0 * exponent * s.get(i, j + 1)
            - if j > 0 {
                j as f64 * s.get(i, j - 1)
            } else {
                0.0
            }
    }
}

#[inline(always)]
fn derivative_kinetic_1d(
    s: &Overlap1d,
    alpha_or_beta: f64,
    beta: f64,
    i: usize,
    j: usize,
    bra: bool,
) -> f64 {
    if bra {
        2.0 * alpha_or_beta * kinetic_1d(s, beta, i + 1, j)
            - if i > 0 {
                i as f64 * kinetic_1d(s, beta, i - 1, j)
            } else {
                0.0
            }
    } else {
        2.0 * alpha_or_beta * kinetic_1d(s, beta, i, j + 1)
            - if j > 0 {
                j as f64 * kinetic_1d(s, beta, i, j - 1)
            } else {
                0.0
            }
    }
}

#[inline(always)]
fn accumulate_primitive_overlap_grad_bra(
    s: &[Overlap1d; 3],
    a: Prim,
    b: Prim,
    scale: f64,
    gradient: &mut [f64],
    mut value: Option<&mut [f64]>,
) {
    let comps_a = cart_components(a.l);
    let comps_b = cart_components(b.l);
    let ncart = comps_a.len() * comps_b.len();
    debug_assert_eq!(gradient.len(), 3 * ncart);
    debug_assert!(value.as_ref().is_none_or(|out| out.len() == ncart));

    for (ia, &ca) in comps_a.iter().enumerate() {
        for (ib, &cb) in comps_b.iter().enumerate() {
            let index = ia * comps_b.len() + ib;
            let sx = s[0].get(ca[0], cb[0]);
            let sy = s[1].get(ca[1], cb[1]);
            let sz = s[2].get(ca[2], cb[2]);
            let dx = derivative_overlap_1d(&s[0], a.exp, ca[0], cb[0], true);
            let dy = derivative_overlap_1d(&s[1], a.exp, ca[1], cb[1], true);
            let dz = derivative_overlap_1d(&s[2], a.exp, ca[2], cb[2], true);
            gradient[index] += scale * dx * sy * sz;
            gradient[ncart + index] += scale * sx * dy * sz;
            gradient[2 * ncart + index] += scale * sx * sy * dz;
            if let Some(out) = value.as_deref_mut() {
                out[index] += scale * sx * sy * sz;
            }
        }
    }
}

#[inline(always)]
fn for_each_primitive_kinetic_grad_bra(
    s: &[Overlap1d; 3],
    a: Prim,
    b: Prim,
    scale: f64,
    mut emit: impl FnMut(usize, [f64; 3], [f64; 3]),
) {
    let comps_a = cart_components(a.l);
    let comps_b = cart_components(b.l);

    for (ia, &ca) in comps_a.iter().enumerate() {
        for (ib, &cb) in comps_b.iter().enumerate() {
            let index = ia * comps_b.len() + ib;
            let sx = s[0].get(ca[0], cb[0]);
            let sy = s[1].get(ca[1], cb[1]);
            let sz = s[2].get(ca[2], cb[2]);
            let tx = kinetic_1d(&s[0], b.exp, ca[0], cb[0]);
            let ty = kinetic_1d(&s[1], b.exp, ca[1], cb[1]);
            let tz = kinetic_1d(&s[2], b.exp, ca[2], cb[2]);
            let dx = derivative_overlap_1d(&s[0], a.exp, ca[0], cb[0], true);
            let dy = derivative_overlap_1d(&s[1], a.exp, ca[1], cb[1], true);
            let dz = derivative_overlap_1d(&s[2], a.exp, ca[2], cb[2], true);
            let dtx = derivative_kinetic_1d(&s[0], a.exp, b.exp, ca[0], cb[0], true);
            let dty = derivative_kinetic_1d(&s[1], a.exp, b.exp, ca[1], cb[1], true);
            let dtz = derivative_kinetic_1d(&s[2], a.exp, b.exp, ca[2], cb[2], true);
            emit(
                index,
                [
                    scale * (dtx * sy * sz + dx * ty * sz + dx * sy * tz),
                    scale * (tx * dy * sz + sx * dty * sz + sx * dy * tz),
                    scale * (tx * sy * dz + sx * ty * dz + sx * sy * dtz),
                ],
                [
                    scale * dx * sy * sz,
                    scale * sx * dy * sz,
                    scale * sx * sy * dz,
                ],
            );
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn accumulate_primitive_kinetic_grad_bra(
    s: &[Overlap1d; 3],
    a: Prim,
    b: Prim,
    scale: f64,
    kinetic: &mut [f64],
    mut overlap: Option<&mut [f64]>,
) {
    let ncart = n_cart(a.l) * n_cart(b.l);
    debug_assert_eq!(kinetic.len(), 3 * ncart);
    debug_assert!(overlap.as_ref().is_none_or(|out| out.len() == 3 * ncart));
    for_each_primitive_kinetic_grad_bra(s, a, b, scale, |index, t, s| {
        for axis in 0..3 {
            kinetic[axis * ncart + index] += t[axis];
            if let Some(out) = overlap.as_deref_mut() {
                out[axis * ncart + index] += s[axis];
            }
        }
    });
}

/// Accumulate all three bra-center derivatives of a primitive overlap block.
///
/// This follows libcint `autocode/grad1.c::CINTgout1e_int1e_ipovlp`: build
/// only the active bra-raised overlap ladder, then emit the three component
/// products directly.
pub(crate) fn overlap_grad_bra_into(
    a: Prim,
    b: Prim,
    scale: f64,
    out: &mut [f64],
    scratch: &mut Grad1eScratch,
) {
    debug_assert!(a.l < MAX_L && b.l < MAX_L);
    let pair = make_pair(a.exp, a.center, b.exp, b.center);
    overlap_tables_into(&mut scratch.tables, &pair, a.center, b.center, a.l + 1, b.l);
    accumulate_primitive_overlap_grad_bra(&scratch.tables, a, b, scale, out, None);
}

/// Accumulate a primitive overlap value and all three bra-center derivatives
/// from one recurrence table.
///
/// The projector half-integral path consumes both outputs for the same shell
/// pair. Building the `l_a + 1` table once avoids repeating the complete value
/// recurrence before `int1e_ipovlp`-shaped derivative evaluation.
#[cfg(test)]
pub(crate) fn overlap_value_grad_bra_into(
    a: Prim,
    b: Prim,
    scale: f64,
    value: &mut [f64],
    gradient: &mut [f64],
    scratch: &mut Grad1eScratch,
) {
    debug_assert!(a.l < MAX_L && b.l < MAX_L);
    let pair = make_pair(a.exp, a.center, b.exp, b.center);
    overlap_tables_into(&mut scratch.tables, &pair, a.center, b.center, a.l + 1, b.l);
    accumulate_primitive_overlap_grad_bra(&scratch.tables, a, b, scale, gradient, Some(value));
}

/// Accumulate all three bra-center derivatives of a primitive kinetic block.
///
/// The table bounds and straight-line component products mirror libcint
/// `autocode/grad1.c::CINTgout1e_int1e_ipkin`.
#[cfg(test)]
pub(crate) fn kinetic_grad_bra_into(
    a: Prim,
    b: Prim,
    scale: f64,
    out: &mut [f64],
    scratch: &mut Grad1eScratch,
) {
    debug_assert!(a.l < MAX_L && b.l < MAX_L);
    let pair = make_pair(a.exp, a.center, b.exp, b.center);
    overlap_tables_into(
        &mut scratch.tables,
        &pair,
        a.center,
        b.center,
        a.l + 1,
        b.l + 2,
    );
    accumulate_primitive_kinetic_grad_bra(&scratch.tables, a, b, scale, out, None);
}

/// Contract one primitive `int1e_ipkin` block with a Cartesian AO-density tile.
///
/// This shares the derivative expressions and recurrence with
/// [`kinetic_grad_bra_into`] but emits only the three PySCF
/// `grad.rhf.get_hcore` scalars, avoiding a component-major shell block.
pub(crate) fn kinetic_grad_bra_contract(
    a: Prim,
    b: Prim,
    scale: f64,
    density: &[f64],
    out: &mut [f64; 3],
    scratch: &mut Grad1eScratch,
) {
    debug_assert!(a.l < MAX_L && b.l < MAX_L);
    debug_assert_eq!(density.len(), n_cart(a.l) * n_cart(b.l));
    let pair = make_pair(a.exp, a.center, b.exp, b.center);
    overlap_tables_into(
        &mut scratch.tables,
        &pair,
        a.center,
        b.center,
        a.l + 1,
        b.l + 2,
    );
    for_each_primitive_kinetic_grad_bra(&scratch.tables, a, b, scale, |index, kinetic, _| {
        for axis in 0..3 {
            out[axis] += density[index] * kinetic[axis];
        }
    });
}

#[cfg(test)]
#[inline(always)]
fn second_overlap_1d(s: &Overlap1d, alpha: f64, i: usize, j: usize) -> f64 {
    4.0 * alpha * alpha * s.get(i + 2, j) - 2.0 * alpha * (2 * i + 1) as f64 * s.get(i, j)
        + if i >= 2 {
            (i * (i - 1)) as f64 * s.get(i - 2, j)
        } else {
            0.0
        }
}

#[cfg(test)]
#[inline(always)]
fn second_kinetic_1d(s: &Overlap1d, alpha: f64, beta: f64, i: usize, j: usize) -> f64 {
    4.0 * alpha * alpha * kinetic_1d(s, beta, i + 2, j)
        - 2.0 * alpha * (2 * i + 1) as f64 * kinetic_1d(s, beta, i, j)
        + if i >= 2 {
            (i * (i - 1)) as f64 * kinetic_1d(s, beta, i - 2, j)
        } else {
            0.0
        }
}

/// Accumulate primitive overlap value, bra gradient (`3 * ncart`), and optional
/// bra Hessian (`6 * ncart` in `[(0,0),(0,1),(0,2),(1,1),(1,2),(2,2)]` order)
/// from a single 1D Obara–Saika recurrence table.
#[cfg(test)]
pub(crate) fn overlap_hess_bra_into(
    a: Prim,
    b: Prim,
    scale: f64,
    value: &mut [f64],
    gradient: &mut [f64],
    mut hessian: Option<&mut [f64]>,
    scratch: &mut Grad1eScratch,
) {
    let i_max = a.l + if hessian.is_some() { 2 } else { 1 };
    debug_assert!(i_max < TBL && b.l < TBL);
    let pair = make_pair(a.exp, a.center, b.exp, b.center);
    overlap_tables_into(&mut scratch.tables, &pair, a.center, b.center, i_max, b.l);
    let comps_a = cart_components(a.l);
    let comps_b = cart_components(b.l);
    let ncart = comps_a.len() * comps_b.len();
    debug_assert_eq!(value.len(), ncart);
    debug_assert_eq!(gradient.len(), 3 * ncart);
    debug_assert!(hessian.as_ref().is_none_or(|h| h.len() == 6 * ncart));
    let s = &scratch.tables;
    for (ia, &ca) in comps_a.iter().enumerate() {
        for (ib, &cb) in comps_b.iter().enumerate() {
            let idx = ia * comps_b.len() + ib;
            let sx = s[0].get(ca[0], cb[0]);
            let sy = s[1].get(ca[1], cb[1]);
            let sz = s[2].get(ca[2], cb[2]);
            let dx = derivative_overlap_1d(&s[0], a.exp, ca[0], cb[0], true);
            let dy = derivative_overlap_1d(&s[1], a.exp, ca[1], cb[1], true);
            let dz = derivative_overlap_1d(&s[2], a.exp, ca[2], cb[2], true);
            value[idx] += scale * sx * sy * sz;
            gradient[idx] += scale * dx * sy * sz;
            gradient[ncart + idx] += scale * sx * dy * sz;
            gradient[2 * ncart + idx] += scale * sx * sy * dz;
            if let Some(h) = hessian.as_deref_mut() {
                let d2x = second_overlap_1d(&s[0], a.exp, ca[0], cb[0]);
                let d2y = second_overlap_1d(&s[1], a.exp, ca[1], cb[1]);
                let d2z = second_overlap_1d(&s[2], a.exp, ca[2], cb[2]);
                h[idx] += scale * d2x * sy * sz;
                h[ncart + idx] += scale * dx * dy * sz;
                h[2 * ncart + idx] += scale * dx * sy * dz;
                h[3 * ncart + idx] += scale * sx * d2y * sz;
                h[4 * ncart + idx] += scale * sx * dy * dz;
                h[5 * ncart + idx] += scale * sx * sy * d2z;
            }
        }
    }
}

/// Accumulate bra first derivatives (`3 * ncart`) and optional bra second
/// derivatives (`6 * ncart` in `[(0,0),(0,1),(0,2),(1,1),(1,2),(2,2)]` order)
/// of kinetic and/or overlap from a single 1D Obara–Saika recurrence table.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn kin_ovlp_hess_bra(
    a: Prim,
    b: Prim,
    scale: f64,
    mut kin_grad: Option<&mut [f64]>,
    mut ovlp_grad: Option<&mut [f64]>,
    mut kin_hess: Option<&mut [f64]>,
    mut ovlp_hess: Option<&mut [f64]>,
    scratch: &mut Grad1eScratch,
) {
    let want_kin = kin_grad.is_some() || kin_hess.is_some();
    let want_ovlp = ovlp_grad.is_some() || ovlp_hess.is_some();
    if !want_kin && !want_ovlp {
        return;
    }
    let want_hess = kin_hess.is_some() || ovlp_hess.is_some();
    let i_max = a.l + if want_hess { 2 } else { 1 };
    let j_max = b.l + if want_kin { 2 } else { 0 };
    debug_assert!(i_max < TBL && j_max < TBL);
    let pair = make_pair(a.exp, a.center, b.exp, b.center);
    overlap_tables_into(&mut scratch.tables, &pair, a.center, b.center, i_max, j_max);
    let comps_a = cart_components(a.l);
    let comps_b = cart_components(b.l);
    let ncart = comps_a.len() * comps_b.len();
    let s = &scratch.tables;
    for (ia, &ca) in comps_a.iter().enumerate() {
        for (ib, &cb) in comps_b.iter().enumerate() {
            let idx = ia * comps_b.len() + ib;
            let sx = s[0].get(ca[0], cb[0]);
            let sy = s[1].get(ca[1], cb[1]);
            let sz = s[2].get(ca[2], cb[2]);
            let dx = derivative_overlap_1d(&s[0], a.exp, ca[0], cb[0], true);
            let dy = derivative_overlap_1d(&s[1], a.exp, ca[1], cb[1], true);
            let dz = derivative_overlap_1d(&s[2], a.exp, ca[2], cb[2], true);
            if let Some(og) = ovlp_grad.as_deref_mut() {
                og[idx] += scale * dx * sy * sz;
                og[ncart + idx] += scale * sx * dy * sz;
                og[2 * ncart + idx] += scale * sx * sy * dz;
            }
            let (d2x, d2y, d2z) = if want_hess {
                (
                    second_overlap_1d(&s[0], a.exp, ca[0], cb[0]),
                    second_overlap_1d(&s[1], a.exp, ca[1], cb[1]),
                    second_overlap_1d(&s[2], a.exp, ca[2], cb[2]),
                )
            } else {
                (0.0, 0.0, 0.0)
            };
            if let Some(oh) = ovlp_hess.as_deref_mut() {
                oh[idx] += scale * d2x * sy * sz;
                oh[ncart + idx] += scale * dx * dy * sz;
                oh[2 * ncart + idx] += scale * dx * sy * dz;
                oh[3 * ncart + idx] += scale * sx * d2y * sz;
                oh[4 * ncart + idx] += scale * sx * dy * dz;
                oh[5 * ncart + idx] += scale * sx * sy * d2z;
            }
            if want_kin {
                let tx = kinetic_1d(&s[0], b.exp, ca[0], cb[0]);
                let ty = kinetic_1d(&s[1], b.exp, ca[1], cb[1]);
                let tz = kinetic_1d(&s[2], b.exp, ca[2], cb[2]);
                let dtx = derivative_kinetic_1d(&s[0], a.exp, b.exp, ca[0], cb[0], true);
                let dty = derivative_kinetic_1d(&s[1], a.exp, b.exp, ca[1], cb[1], true);
                let dtz = derivative_kinetic_1d(&s[2], a.exp, b.exp, ca[2], cb[2], true);
                if let Some(kg) = kin_grad.as_deref_mut() {
                    kg[idx] += scale * (dtx * sy * sz + dx * ty * sz + dx * sy * tz);
                    kg[ncart + idx] += scale * (tx * dy * sz + sx * dty * sz + sx * dy * tz);
                    kg[2 * ncart + idx] += scale * (tx * sy * dz + sx * ty * dz + sx * sy * dtz);
                }
                if let Some(kh) = kin_hess.as_deref_mut() {
                    let d2tx = second_kinetic_1d(&s[0], a.exp, b.exp, ca[0], cb[0]);
                    let d2ty = second_kinetic_1d(&s[1], a.exp, b.exp, ca[1], cb[1]);
                    let d2tz = second_kinetic_1d(&s[2], a.exp, b.exp, ca[2], cb[2]);
                    kh[idx] += scale * (d2tx * sy * sz + d2x * (ty * sz + sy * tz));
                    kh[ncart + idx] += scale * (dtx * dy * sz + dx * dty * sz + dx * dy * tz);
                    kh[2 * ncart + idx] += scale * (dtx * sy * dz + dx * ty * dz + dx * sy * dtz);
                    kh[3 * ncart + idx] += scale * (sx * d2ty * sz + d2y * (tx * sz + sx * tz));
                    kh[4 * ncart + idx] += scale * (tx * dy * dz + sx * dty * dz + sx * dy * dtz);
                    kh[5 * ncart + idx] += scale * (sx * sy * d2tz + d2z * (tx * sy + sx * ty));
                }
            }
        }
    }
}

/// Accumulate bra derivatives of kinetic and overlap from one recurrence table.
#[cfg(test)]
pub(crate) fn kinetic_overlap_grad_bra_into(
    a: Prim,
    b: Prim,
    scale: f64,
    kinetic: &mut [f64],
    overlap: &mut [f64],
    scratch: &mut Grad1eScratch,
) {
    debug_assert!(a.l < MAX_L && b.l < MAX_L);
    let pair = make_pair(a.exp, a.center, b.exp, b.center);
    overlap_tables_into(
        &mut scratch.tables,
        &pair,
        a.center,
        b.center,
        a.l + 1,
        b.l + 2,
    );
    accumulate_primitive_kinetic_grad_bra(&scratch.tables, a, b, scale, kinetic, Some(overlap));
}

/// Accumulate `scale · ⟨a| (r-O)_k |b⟩` (Cartesian dipole) into the three
/// component blocks `out_x`, `out_y`, `out_z`, with multipole origin `o`.
pub fn dipole_into(
    a: Prim,
    b: Prim,
    o: Vec3,
    scale: f64,
    out_x: &mut [f64],
    out_y: &mut [f64],
    out_z: &mut [f64],
) {
    let Prim {
        exp: alpha,
        center: a,
        l: la,
    } = a;
    let Prim {
        exp: beta,
        center: b,
        l: lb,
    } = b;
    let pair = make_pair(alpha, a, beta, b);
    let bases = overlap_bases(&pair);
    // Multipole tables along each axis: m[axis][i][j][e], e in {0,1}.
    let mut m = [[[[0.0f64; 2]; TBL]; TBL]; 3];
    for axis in 0..3 {
        let pa = pair.p_center[axis] - a[axis];
        let pb = pair.p_center[axis] - b[axis];
        let po = pair.p_center[axis] - o[axis];
        let base = bases[axis];
        let s = overlap_1d(&pair, pa, pb, base, la, lb);
        let h = pair.one_over_2p;
        for i in 0..=la {
            for j in 0..=lb {
                m[axis][i][j][0] = s.get(i, j);
                // e = 1 multipole: M(i,j,1) = po·S(i,j) + (1/2p)[i·S(i-1,j)+j·S(i,j-1)]
                let from_i = if i >= 1 {
                    i as f64 * s.get(i - 1, j)
                } else {
                    0.0
                };
                let from_j = if j >= 1 {
                    j as f64 * s.get(i, j - 1)
                } else {
                    0.0
                };
                m[axis][i][j][1] = po * s.get(i, j) + h * (from_i + from_j);
            }
        }
    }

    let comps_a = cart_components(la);
    let comps_b = cart_components(lb);
    let nb = n_cart(lb);
    for (ia, ca) in comps_a.iter().enumerate() {
        for (ib, cb) in comps_b.iter().enumerate() {
            let s0 = [
                m[0][ca[0]][cb[0]][0],
                m[1][ca[1]][cb[1]][0],
                m[2][ca[2]][cb[2]][0],
            ];
            let m1 = [
                m[0][ca[0]][cb[0]][1],
                m[1][ca[1]][cb[1]][1],
                m[2][ca[2]][cb[2]][1],
            ];
            let idx = ia * nb + ib;
            out_x[idx] += scale * m1[0] * s0[1] * s0[2];
            out_y[idx] += scale * s0[0] * m1[1] * s0[2];
            out_z[idx] += scale * s0[0] * s0[1] * m1[2];
        }
    }
}

/// Accumulate `scale · Σ_C (−Z_C) ⟨a| 1/|r−C| |b⟩` (nuclear attraction) into
/// `out`, summed over the given point charges `charges = [(C, Z)]`.
///
/// Builds `Θ^m(a, 0)` by the OS vertical recurrence with the Boys auxiliary
/// index, then transfers angular momentum to centre B by the horizontal
/// recurrence `(a, b+1_j) = (a+1_j, b) + (A−B)_j (a, b)`.
pub fn nuclear_into(a: Prim, b: Prim, charges: &[(Vec3, f64)], scale: f64, out: &mut [f64]) {
    let Prim {
        exp: alpha,
        center: a,
        l: la,
    } = a;
    let Prim {
        exp: beta,
        center: b,
        l: lb,
    } = b;
    let pair = make_pair(alpha, a, beta, b);
    let p = pair.p;
    let k_ab = (-pair.mu * pair.ab2).exp();
    let total_l = la + lb;
    let ab = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

    let comps_a = cart_components(la);
    let comps_b = cart_components(lb);
    let nb = n_cart(lb);

    // One set of scratch buffers per primitive pair, reused for every charge.
    // Per-charge heap allocation serialized threads on the global allocator.
    let mut fm = vec![0.0f64; total_l + 1];
    let mut theta = Vec::new();
    let mut hrr_cache = vec![f64::NAN; nuclear_hrr_cache_len(total_l, lb)];
    for &(c, z) in charges {
        // Boys arguments: U = p |P - C|².
        let pc = [
            pair.p_center[0] - c[0],
            pair.p_center[1] - c[1],
            pair.p_center[2] - c[2],
        ];
        let u = p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
        fm.fill(0.0);
        boys_array(total_l, u, &mut fm);

        // Base Θ^m(0,0,0) = (2π/p) K_AB F_m(U).
        let pref = 2.0 * std::f64::consts::PI / p * k_ab;
        let pa = [
            pair.p_center[0] - a[0],
            pair.p_center[1] - a[1],
            pair.p_center[2] - a[2],
        ];

        // Vertical recurrence: theta[triple] = vec over m of Θ^m(triple, 0).
        nuclear_vertical_into(total_l, p, pa, pc, &fm, pref, &mut theta);

        // Horizontal recurrence on B, memoized within this nucleus.
        hrr_cache.fill(f64::NAN);
        for (ia, ca) in comps_a.iter().enumerate() {
            for (ib, cb) in comps_b.iter().enumerate() {
                let g = hrr(
                    [ca[0] as u8, ca[1] as u8, ca[2] as u8],
                    [cb[0] as u8, cb[1] as u8, cb[2] as u8],
                    ab,
                    &theta,
                    &mut hrr_cache,
                    total_l,
                );
                out[ia * nb + ib] += scale * (-z) * g;
            }
        }
    }
}

/// Accumulate finite-Gaussian nuclear attraction
/// `scale · Σ_C (−Z_C) ⟨a|erf(ω_C|r−C|)/|r−C||b⟩`.
///
/// This is the open-boundary `int3c2e`/fake-charge operation used by PySCF
/// `gto.pp_int.get_gth_pp`. Its OS recurrence is identical to
/// [`nuclear_into`]; only the Boys values use the attenuated Coulomb kernel.
fn nuclear_range_separated_into(
    a: Prim,
    b: Prim,
    charges: &[(Vec3, f64, f64)],
    scale: f64,
    out: &mut [f64],
    complementary: bool,
) {
    let Prim {
        exp: alpha,
        center: a,
        l: la,
    } = a;
    let Prim {
        exp: beta,
        center: b,
        l: lb,
    } = b;
    let pair = make_pair(alpha, a, beta, b);
    let p = pair.p;
    let k_ab = (-pair.mu * pair.ab2).exp();
    let total_l = la + lb;
    let ab = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

    let comps_a = cart_components(la);
    let comps_b = cart_components(lb);
    let nb = n_cart(lb);

    // One set of scratch buffers per primitive pair, reused for every charge.
    // Per-charge heap allocation serialized threads on the global allocator.
    let mut fm = vec![0.0f64; total_l + 1];
    let mut theta = Vec::new();
    let mut hrr_cache = vec![f64::NAN; nuclear_hrr_cache_len(total_l, lb)];
    for &(c, z, omega) in charges {
        let pc = [
            pair.p_center[0] - c[0],
            pair.p_center[1] - c[1],
            pair.p_center[2] - c[2],
        ];
        let u = p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
        fm.fill(0.0);
        if complementary {
            boys_array_erfc(total_l, u, p, omega, &mut fm);
        } else {
            boys_array_erf(total_l, u, p, omega, &mut fm);
        }

        let pref = 2.0 * std::f64::consts::PI / p * k_ab;
        let pa = [
            pair.p_center[0] - a[0],
            pair.p_center[1] - a[1],
            pair.p_center[2] - a[2],
        ];
        nuclear_vertical_into(total_l, p, pa, pc, &fm, pref, &mut theta);

        hrr_cache.fill(f64::NAN);
        for (ia, ca) in comps_a.iter().enumerate() {
            for (ib, cb) in comps_b.iter().enumerate() {
                let g = hrr(
                    [ca[0] as u8, ca[1] as u8, ca[2] as u8],
                    [cb[0] as u8, cb[1] as u8, cb[2] as u8],
                    ab,
                    &theta,
                    &mut hrr_cache,
                    total_l,
                );
                let signed_charge = if complementary { z } else { -z };
                out[ia * nb + ib] += scale * signed_charge * g;
            }
        }
    }
}

/// Accumulate finite-Gaussian nuclear attraction
/// `scale · Σ_C (−Z_C) ⟨a|erf(ω_C|r−C|)/|r−C||b⟩`.
pub fn nuclear_erf_into(
    a: Prim,
    b: Prim,
    charges: &[(Vec3, f64, f64)],
    scale: f64,
    out: &mut [f64],
) {
    nuclear_range_separated_into(a, b, charges, scale, out, false);
}

/// Accumulate the positive short-range correction
/// `scale · Σ_C Z_C ⟨a|erfc(ω_C|r−C|)/|r−C||b⟩`.
///
/// Adding this to ordinary point-charge attraction gives the finite GTH
/// attraction without cancellation in the assembled AO matrix.
pub fn nuclear_erfc_correction_into(
    a: Prim,
    b: Prim,
    charges: &[(Vec3, f64, f64)],
    scale: f64,
    out: &mut [f64],
) {
    nuclear_range_separated_into(a, b, charges, scale, out, true);
}

fn binomial(n: usize, k: usize) -> f64 {
    if k > n {
        return 0.0;
    }
    let k = k.min(n - k);
    (0..k).fold(1.0, |value, index| {
        value * (n - index) as f64 / (index + 1) as f64
    })
}

fn centered_gaussian_moment(power: usize, exponent: f64) -> f64 {
    if power % 2 == 1 {
        return 0.0;
    }
    let pairs = power / 2;
    let mut value = (std::f64::consts::PI / exponent).sqrt();
    for pair in 1..=pairs {
        value *= (2 * pair - 1) as f64 / (2.0 * exponent);
    }
    value
}

#[allow(clippy::too_many_arguments)]
fn gaussian_polynomial_axis(
    alpha: f64,
    a: f64,
    angular_a: usize,
    beta: f64,
    b: f64,
    angular_b: usize,
    gamma: f64,
    c: f64,
    operator_power: usize,
) -> f64 {
    let exponent = alpha + beta + gamma;
    let product_center = (alpha * a + beta * b + gamma * c) / exponent;
    let prefactor = (-alpha * (a - product_center).powi(2)
        - beta * (b - product_center).powi(2)
        - gamma * (c - product_center).powi(2))
    .exp();
    let mut value = 0.0;
    for ka in 0..=angular_a {
        let coeff_a = binomial(angular_a, ka) * (product_center - a).powi((angular_a - ka) as i32);
        for kb in 0..=angular_b {
            let coeff_b =
                binomial(angular_b, kb) * (product_center - b).powi((angular_b - kb) as i32);
            for ko in 0..=operator_power {
                let coeff_o = binomial(operator_power, ko)
                    * (product_center - c).powi((operator_power - ko) as i32);
                value +=
                    coeff_a * coeff_b * coeff_o * centered_gaussian_moment(ka + kb + ko, exponent);
            }
        }
    }
    prefactor * value
}

/// Accumulate one raw Cartesian moment over a primitive Gaussian pair.
///
/// The operator is `(r - origin)^powers`. The output uses the standard
/// row-major Cartesian shell-pair order.
pub fn cartesian_moment_into(
    a: Prim,
    b: Prim,
    origin: Vec3,
    powers: [usize; 3],
    scale: f64,
    out: &mut [f64],
) {
    let components_a = cart_components(a.l);
    let components_b = cart_components(b.l);
    let count_b = n_cart(b.l);
    debug_assert_eq!(out.len(), components_a.len() * components_b.len());
    for (index_a, component_a) in components_a.iter().enumerate() {
        for (index_b, component_b) in components_b.iter().enumerate() {
            let mut value = scale;
            for axis in 0..3 {
                value *= gaussian_polynomial_axis(
                    a.exp,
                    a.center[axis],
                    component_a[axis],
                    b.exp,
                    b.center[axis],
                    component_b[axis],
                    0.0,
                    origin[axis],
                    powers[axis],
                );
            }
            out[index_a * count_b + index_b] += value;
        }
    }
}

fn multinomial3(total: usize, x: usize, y: usize, z: usize) -> f64 {
    debug_assert_eq!(x + y + z, total);
    binomial(total, x) * binomial(total - x, y)
}

/// Accumulate
/// `scale · ⟨a|exp(−γ|r−C|²)|r−C|^(2n)|b⟩`
/// into a Cartesian primitive shell-pair block.
pub fn gaussian_radial_moment_into(
    a: Prim,
    b: Prim,
    center: Vec3,
    gamma: f64,
    radial_order: usize,
    scale: f64,
    out: &mut [f64],
) {
    let comps_a = cart_components(a.l);
    let comps_b = cart_components(b.l);
    let nb = n_cart(b.l);
    for (ia, ca) in comps_a.iter().enumerate() {
        for (ib, cb) in comps_b.iter().enumerate() {
            let mut value = 0.0;
            for nx in 0..=radial_order {
                for ny in 0..=(radial_order - nx) {
                    let nz = radial_order - nx - ny;
                    let coefficient = multinomial3(radial_order, nx, ny, nz);
                    let mut axes = [0.0; 3];
                    for axis in 0..3 {
                        let operator_power = 2 * [nx, ny, nz][axis];
                        axes[axis] = gaussian_polynomial_axis(
                            a.exp,
                            a.center[axis],
                            ca[axis],
                            b.exp,
                            b.center[axis],
                            cb[axis],
                            gamma,
                            center[axis],
                            operator_power,
                        );
                    }
                    value += coefficient * axes[0] * axes[1] * axes[2];
                }
            }
            out[ia * nb + ib] += scale * value;
        }
    }
}

/// Accumulate a linear combination of the first four centered Gaussian radial
/// moments into one Cartesian primitive shell-pair block.
///
/// The shared Gaussian product centre and the one-dimensional even moments
/// are evaluated once per Cartesian AO pair. This is the published GTH/HGH
/// local polynomial envelope, whose coefficients multiply radial orders
/// `0..coefficients.len()`.
pub fn gaussian_radial_polynomial_into(
    a: Prim,
    b: Prim,
    center: Vec3,
    gamma: f64,
    coefficients: &[f64],
    scale: f64,
    out: &mut [f64],
) {
    assert!(
        coefficients.len() <= 4,
        "Gaussian radial polynomials support the four published GTH/HGH terms"
    );
    if coefficients.is_empty() {
        return;
    }
    let max_order = coefficients.len() - 1;
    let comps_a = cart_components(a.l);
    let comps_b = cart_components(b.l);
    let nb = n_cart(b.l);
    for (ia, ca) in comps_a.iter().enumerate() {
        for (ib, cb) in comps_b.iter().enumerate() {
            let mut axis_moments = [[0.0; 4]; 3];
            for axis in 0..3 {
                for order in 0..=max_order {
                    axis_moments[axis][order] = gaussian_polynomial_axis(
                        a.exp,
                        a.center[axis],
                        ca[axis],
                        b.exp,
                        b.center[axis],
                        cb[axis],
                        gamma,
                        center[axis],
                        2 * order,
                    );
                }
            }
            let mut value = 0.0;
            for (radial_order, &radial_coefficient) in coefficients.iter().enumerate() {
                if radial_coefficient == 0.0 {
                    continue;
                }
                let mut radial_value = 0.0;
                for nx in 0..=radial_order {
                    for ny in 0..=(radial_order - nx) {
                        let nz = radial_order - nx - ny;
                        radial_value += multinomial3(radial_order, nx, ny, nz)
                            * axis_moments[0][nx]
                            * axis_moments[1][ny]
                            * axis_moments[2][nz];
                    }
                }
                value += radial_coefficient * radial_value;
            }
            out[ia * nb + ib] += scale * value;
        }
    }
}

/// Accumulate `scale · Σ_{k∈{x,y,z}} ⟨∂_k a| V |∂_k b⟩` (the spin-free **pVp**
/// primitive block) into `out`, with `V = Σ_C (−Z_C)/|r−C|` over the point
/// charges `charges = [(C, Z)]` — the same charge list and sign convention as
/// [`nuclear_into`].
///
/// Each Cartesian gradient component is the standard angular-momentum shift at
/// the primitive level,
///
/// ```text
///   ∂_k g_a = 2α · g_{a+1_k} − a_k · g_{a−1_k},
/// ```
///
/// applied on both bra and ket, so every `(a, b)` element is a fixed linear
/// combination of up to four **ordinary nuclear-attraction integrals** with the
/// bra/ket angular momenta shifted by ±1. The four shifted shell-pair blocks
/// are evaluated once per primitive pair by [`nuclear_into`] (the existing
/// kernel — no new recurrences) and combined here:
///
/// ```text
///   Σ_k [ 4αβ · N(a+1_k, b+1_k) − 2α·b_k · N(a+1_k, b−1_k)
///         − 2β·a_k · N(a−1_k, b+1_k) + a_k·b_k · N(a−1_k, b−1_k) ].
/// ```
///
/// The output block is row-major `n_cart(a.l) × n_cart(b.l)`, as for the other
/// one-electron primitives in this module.
///
/// # Panics
/// If `a.l` or `b.l` exceeds `MAX_L − 1`: the derivative raises the shell to
/// `l + 1`, which must stay within the engine's validated [`MAX_L`].
pub fn pvp_nuclear_into(a: Prim, b: Prim, charges: &[(Vec3, f64)], scale: f64, out: &mut [f64]) {
    let (la, lb) = (a.l, b.l);
    assert!(
        la < MAX_L && lb < MAX_L,
        "pVp requires shell l <= {} (the derivative raises l by 1), got la={la}, lb={lb}",
        MAX_L - 1
    );
    let (alpha, beta) = (a.exp, b.exp);
    let shifted = |li: usize, lj: usize| {
        let mut blk = vec![0.0; n_cart(li) * n_cart(lj)];
        nuclear_into(
            Prim::new(a.exp, a.center, li),
            Prim::new(b.exp, b.center, lj),
            charges,
            1.0,
            &mut blk,
        );
        blk
    };
    let n_pp = shifted(la + 1, lb + 1);
    let n_pm = (lb > 0).then(|| shifted(la + 1, lb - 1));
    let n_mp = (la > 0).then(|| shifted(la - 1, lb + 1));
    let n_mm = (la > 0 && lb > 0).then(|| shifted(la - 1, lb - 1));

    let nb = n_cart(lb);
    let nbp = n_cart(lb + 1);
    let nbm = if lb > 0 { n_cart(lb - 1) } else { 0 };
    for (ia, ca) in cart_components(la).iter().enumerate() {
        for (ib, cb) in cart_components(lb).iter().enumerate() {
            let mut v = 0.0;
            for k in 0..3 {
                let mut cap = *ca;
                cap[k] += 1;
                let rp = cart_index(cap);
                let mut cbp = *cb;
                cbp[k] += 1;
                let cp = cart_index(cbp);
                v += 4.0 * alpha * beta * n_pp[rp * nbp + cp];
                let cm = (cb[k] > 0).then(|| {
                    let mut cbm = *cb;
                    cbm[k] -= 1;
                    cart_index(cbm)
                });
                if let Some(cm) = cm {
                    v -= 2.0 * alpha * cb[k] as f64 * n_pm.as_ref().unwrap()[rp * nbm + cm];
                }
                if ca[k] > 0 {
                    let mut cam = *ca;
                    cam[k] -= 1;
                    let rm = cart_index(cam);
                    v -= 2.0 * beta * ca[k] as f64 * n_mp.as_ref().unwrap()[rm * nbp + cp];
                    if let Some(cm) = cm {
                        v += (ca[k] * cb[k]) as f64 * n_mm.as_ref().unwrap()[rm * nbm + cm];
                    }
                }
            }
            out[ia * nb + ib] += scale * v;
        }
    }
}

/// Build `Θ^0(a, 0)` for every Cartesian triple `a` with `|a| <= total_l`.
///
/// Returns a map from triple to `Θ^0`. Intermediate orders `Θ^m` are kept only
/// while building. The recurrence (b = 0 branch) is
///
/// ```text
///   Θ^m(t,0) = (P−A)_i Θ^m(a,0) − (P−C)_i Θ^{m+1}(a,0)
///            + (a_i/2p)[ Θ^m(a−1_i,0) − Θ^{m+1}(a−1_i,0) ],   a = t − 1_i.
/// ```
const fn cumulative_cart_count(lmax: usize) -> usize {
    (lmax + 1) * (lmax + 2) * (lmax + 3) / 6
}

#[inline(always)]
fn nuclear_addr(t: [u8; 3]) -> usize {
    let degree = usize::from(t[0]) + usize::from(t[1]) + usize::from(t[2]);
    degree * (degree + 1) * (degree + 2) / 6
        + cart_index([usize::from(t[0]), usize::from(t[1]), usize::from(t[2])])
}

fn nuclear_vertical_into(
    total_l: usize,
    p: f64,
    pa: Vec3,
    pc: Vec3,
    fm: &[f64],
    pref: f64,
    ladder: &mut Vec<f64>,
) {
    debug_assert!(total_l <= 2 * MAX_L);
    // A dense cumulative Cartesian address replaces one hash lookup and one
    // heap allocation per `(triple,m)` ladder. The rectangular stride leaves
    // the inactive high-m tail unused; it is still substantially smaller and
    // more cache-friendly than the former HashMap<Vec<f64>> representation.
    let stride = total_l + 1;
    let naddress = cumulative_cart_count(total_l);
    ladder.clear();
    ladder.resize(naddress * stride, 0.0);
    let one_over_2p = 0.5 / p;

    // |a| = 0.
    for m in 0..=total_l {
        ladder[m] = pref * fm[m];
    }

    for n in 1..=total_l {
        for &component in cart_components(n) {
            let t = [component[0] as u8, component[1] as u8, component[2] as u8];
            // Choose lowering direction: first nonzero component.
            let i = if t[0] > 0 {
                0
            } else if t[1] > 0 {
                1
            } else {
                2
            };
            let mut a = t;
            a[i] -= 1;
            let a_i = a[i] as f64; // exponent in direction i of the source triple

            let mut aa = a; // a - 1_i
            let have_second = aa[i] > 0;
            if have_second {
                aa[i] -= 1;
            }

            let m_count = total_l - n + 1;
            let target_base = nuclear_addr(t) * stride;
            let source_base = nuclear_addr(a) * stride;
            let source2_base = have_second.then(|| nuclear_addr(aa) * stride);
            for m in 0..m_count {
                let mut value =
                    pa[i] * ladder[source_base + m] - pc[i] * ladder[source_base + m + 1];
                if let Some(source2_base) = source2_base {
                    value += a_i
                        * one_over_2p
                        * (ladder[source2_base + m] - ladder[source2_base + m + 1]);
                }
                ladder[target_base + m] = value;
            }
        }
    }

    // Collapse Θ^0 in place. Forward compaction is safe because the source
    // address is never below its destination.
    for address in 0..naddress {
        ladder[address] = ladder[address * stride];
    }
    ladder.truncate(naddress);
}

fn nuclear_hrr_cache_len(total_degree: usize, max_b_degree: usize) -> usize {
    (1..=max_b_degree)
        .map(|b_degree| cumulative_cart_count(total_degree - b_degree) * n_cart(b_degree))
        .sum()
}

#[inline]
fn nuclear_hrr_addr(a: [usize; 3], b: [usize; 3], total_degree: usize) -> usize {
    let b_degree = b[0] + b[1] + b[2];
    debug_assert!(b_degree > 0);
    debug_assert!(a[0] + a[1] + a[2] + b_degree <= total_degree);
    let lower_degrees = (1..b_degree)
        .map(|degree| cumulative_cart_count(total_degree - degree) * n_cart(degree))
        .sum::<usize>();
    lower_degrees
        + nuclear_addr([a[0] as u8, a[1] as u8, a[2] as u8]) * n_cart(b_degree)
        + cart_index(b)
}

/// Horizontal recurrence transferring angular momentum from A to B:
/// `(a, b) = (a+1_j, b−1_j) + (A−B)_j (a, b−1_j)`, with base `(a,0) = Θ^0(a,0)`.
fn hrr(
    a: [u8; 3],
    b: [u8; 3],
    ab: Vec3,
    theta: &[f64],
    cache: &mut [f64],
    cache_total_degree: usize,
) -> f64 {
    if b[0] == 0 && b[1] == 0 && b[2] == 0 {
        return theta[nuclear_addr(a)];
    }
    let key = nuclear_hrr_addr(
        [usize::from(a[0]), usize::from(a[1]), usize::from(a[2])],
        [usize::from(b[0]), usize::from(b[1]), usize::from(b[2])],
        cache_total_degree,
    );
    if !cache[key].is_nan() {
        return cache[key];
    }
    // Lower b along its first nonzero component.
    let j = if b[0] > 0 {
        0
    } else if b[1] > 0 {
        1
    } else {
        2
    };
    let mut b_low = b;
    b_low[j] -= 1;
    let mut a_up = a;
    a_up[j] += 1;

    let v = hrr(a_up, b_low, ab, theta, cache, cache_total_degree)
        + ab[j] * hrr(a, b_low, ab, theta, cache, cache_total_degree);
    cache[key] = v;
    v
}

/// Enumerate Cartesian triples `(i,j,k)` with `i+j+k == n`, canonical order.
fn triples_with_sum(n: usize) -> Vec<[u8; 3]> {
    let mut out = Vec::new();
    for lx in (0..=n).rev() {
        for ly in (0..=(n - lx)).rev() {
            out.push([lx as u8, ly as u8, (n - lx - ly) as u8]);
        }
    }
    out
}

/// One step of the precomputed nuclear-attraction vertical-recurrence plan used
/// by [`GridCoulombPair`]: build the Boys-auxiliary ladder entry of one
/// Cartesian triple from its already-built lower neighbours. The plan depends
/// only on the pair's total angular momentum (the recurrence *structure*); the
/// geometry (`P−A`, `P−C`) enters at evaluation time.
#[derive(Debug, Clone, Copy)]
struct VrrStep {
    /// Ladder offset of the destination triple `t`.
    dst: usize,
    /// Ladder offset of the source triple `a = t − 1_i`.
    src: usize,
    /// Ladder offset of `a − 1_i`, or `usize::MAX` when `a_i == 0`.
    src2: usize,
    /// Lowering direction `i ∈ {0,1,2}`.
    dir: usize,
    /// `a_i` of the source triple (the second-term coefficient).
    a_i: f64,
    /// Number of auxiliary orders `m` to fill at this triple.
    m_count: usize,
}

/// All shell pairs of the same total degree have the same ladder dependencies.
#[derive(Debug)]
struct GridRecurrence {
    plan: Vec<VrrStep>,
    ladder_offs: Vec<usize>,
    ladder_len: usize,
}

impl GridRecurrence {
    fn get(total_l: usize) -> &'static Self {
        // The grid Hessian can raise the pair degree twice.
        static DEGREES: [std::sync::OnceLock<GridRecurrence>; 2 * MAX_L + 3] =
            [const { std::sync::OnceLock::new() }; 2 * MAX_L + 3];
        DEGREES[total_l].get_or_init(|| Self::new(total_l))
    }

    fn new(total_l: usize) -> Self {
        // Triple indexing: level-major, `triples_with_sum` order within a level.
        let mut triples: Vec<[u8; 3]> = Vec::new();
        for n in 0..=total_l {
            triples.extend(triples_with_sum(n));
        }
        // Ladder layout: triple `t` holds `total_l − |t| + 1` auxiliary orders.
        let mut ladder_offs = Vec::with_capacity(triples.len());
        let mut acc = 0usize;
        for t in &triples {
            ladder_offs.push(acc);
            acc += total_l - (t[0] + t[1] + t[2]) as usize + 1;
        }
        let ladder_len = acc;
        // The VRR plan (same lowering choice and arithmetic as
        // `nuclear_vertical`, scheduled level by level).
        let mut plan = Vec::with_capacity(triples.len().saturating_sub(1));
        for (ti, &t) in triples.iter().enumerate() {
            let n = (t[0] + t[1] + t[2]) as usize;
            if n == 0 {
                continue;
            }
            let i = if t[0] > 0 {
                0
            } else if t[1] > 0 {
                1
            } else {
                2
            };
            let mut a_tr = t;
            a_tr[i] -= 1;
            let a_i = f64::from(a_tr[i]);
            let src2 = if a_tr[i] > 0 {
                let mut aa = a_tr;
                aa[i] -= 1;
                ladder_offs[nuclear_addr(aa)]
            } else {
                usize::MAX
            };
            plan.push(VrrStep {
                dst: ladder_offs[ti],
                src: ladder_offs[nuclear_addr(a_tr)],
                src2,
                dir: i,
                a_i,
                m_count: total_l - n + 1,
            });
        }
        Self {
            plan,
            ladder_offs,
            ladder_len,
        }
    }
}

/// Reusable buffers for [`GridCoulombPair::eval_into`], so a caller looping
/// over many grid points performs no per-point allocation. One instance per
/// thread/loop; buffers grow on first use and are reused thereafter.
#[derive(Debug, Default)]
pub struct GridCoulombScratch {
    attenuated: Vec<f64>,
    fm: Vec<f64>,
    ladder: Vec<f64>,
    theta0: Vec<f64>,
}

pub(crate) const GRID_LANES: usize = 16;
type GridLane = [f64; GRID_LANES];

#[derive(Default)]
pub(crate) struct GridPacket {
    ladder: Vec<GridLane>,
    moments: Vec<GridLane>,
    pub(crate) values: Vec<GridLane>,
}

impl GridCoulombPair {
    /// A recurrence instruction acts on a contiguous row of grid points.
    /// Primitive contraction precedes the geometry-only angular transform.
    pub(crate) fn evaluate_packet(
        &self,
        points: &[Vec3; GRID_LANES],
        weights: [f64; 2],
        omega: f64,
        buf: &mut GridPacket,
    ) {
        use crate::math::boys::boys_array4;
        let degree = self.total_l;
        buf.ladder.resize(self.ladder_len, [0.; GRID_LANES]);
        buf.moments.resize(self.ladder_offs.len(), [0.; GRID_LANES]);
        buf.moments.fill([0.; GRID_LANES]);
        for &(p, inv, center, pa, pref) in &self.prims {
            let pc: [GridLane; 3] =
                std::array::from_fn(|axis| points.map(|r| center[axis] - r[axis]));
            let s = if weights[1] != 0. {
                omega * omega / (p + omega * omega)
            } else {
                0.
            };
            for group in 0..GRID_LANES / 4 {
                let start = 4 * group;
                let t = std::array::from_fn(|i| {
                    let g = start + i;
                    p * (pc[0][g] * pc[0][g] + pc[1][g] * pc[1][g] + pc[2][g] * pc[2][g])
                });
                let mut full = [[0.; 4]; 2 * MAX_L + 1];
                let mut lr = [[0.; 4]; 2 * MAX_L + 1];
                if weights[0] != 0. {
                    boys_array4(degree, t, &mut full);
                }
                if weights[1] != 0. {
                    boys_array4(degree, t.map(|x| x * s), &mut lr);
                }
                let mut scale = weights[1] * s.sqrt();
                for m in 0..=degree {
                    for k in 0..4 {
                        buf.ladder[m][start + k] =
                            pref * (weights[0] * full[m][k] + scale * lr[m][k]);
                    }
                    scale *= s;
                }
            }
            for step in self.plan {
                let axis = step.dir;
                let factor = step.a_i * inv;
                for m in 0..step.m_count {
                    let a = buf.ladder[step.src + m];
                    let b = buf.ladder[step.src + m + 1];
                    let row = if step.src2 == usize::MAX {
                        std::array::from_fn(|g| pa[axis] * a[g] - pc[axis][g] * b[g])
                    } else {
                        let c = buf.ladder[step.src2 + m];
                        let d = buf.ladder[step.src2 + m + 1];
                        std::array::from_fn(|g| {
                            pa[axis] * a[g] - pc[axis][g] * b[g] + factor * (c[g] - d[g])
                        })
                    };
                    buf.ladder[step.dst + m] = row;
                }
            }
            for (row, &off) in buf.moments.iter_mut().zip(self.ladder_offs) {
                for (v, x) in row.iter_mut().zip(buf.ladder[off]) {
                    *v += x;
                }
            }
        }
        buf.values.resize(self.hrr.len(), [0.; GRID_LANES]);
        for (row, terms) in buf.values.iter_mut().zip(&self.hrr) {
            let mut sum = [0.; GRID_LANES];
            for &(idx, h) in terms {
                for (v, x) in sum.iter_mut().zip(buf.moments[idx]) {
                    *v += h * x;
                }
            }
            *row = sum;
        }
    }
}

/// Precomputed shell-pair data for **batched grid-point Coulomb integrals**
/// `⟨a| 1/|r−C| |b⟩` — the per-point matrices a semi-numerical exchange (COSX)
/// build needs, evaluated for many points `C` against one shell pair.
///
/// All point-independent work is hoisted into [`GridCoulombPair::new`]:
/// the Gaussian-product quantities of every primitive pair (`p`, `P`, `P−A`,
/// prefactor `scale · 2π/p · K_AB`), the vertical-recurrence *plan* (a flat
/// triple-indexed schedule replacing the per-call `HashMap` ladder of
/// [`nuclear_into`]), and the horizontal recurrence collapsed to a fixed
/// **linear combination** per Cartesian component pair: `(a, b)` is, by the
/// HRR `(a,b) = (a+1_j, b−1_j) + (A−B)_j (a, b−1_j)`, an exact geometry-only
/// linear combination of the `Θ⁰(t, 0)` (and the combination is the same for
/// every primitive pair and every point). [`GridCoulombPair::eval_into`] then
/// does only the point-dependent work: one Boys evaluation and one flat-array
/// VRR sweep per primitive pair, then `n_a·n_b` short dot products.
///
/// Sign convention: the **positive** kernel `1/|r−C|` (no charge, no `−Z`
/// attraction sign): for a unit charge at `C`, the block equals the *negative*
/// of what [`nuclear_into`] accumulates.
#[derive(Debug)]
pub struct GridCoulombPair {
    total_l: usize,
    /// Per primitive pair: `(p, one_over_2p, P, P−A, pref)` with
    /// `pref = scale · (2π/p) · K_AB`.
    prims: Vec<(f64, f64, Vec3, Vec3, f64)>,
    plan: &'static [VrrStep],
    /// Ladder offset of each triple (triple index order: level-major,
    /// [`triples_with_sum`] order within a level).
    ladder_offs: &'static [usize],
    ladder_len: usize,
    /// Per output component pair `(ia, ib)` (row-major `ia·n_b + ib`): the HRR
    /// linear combination `Σ coef · Θ⁰(t)` as `(triple index, coef)` terms.
    hrr: Vec<Vec<(usize, f64)>>,
    na: usize,
    nb: usize,
}

impl GridCoulombPair {
    /// Bound the shared energy and first-derivative schedules once per degree.
    pub(crate) fn schedule_bytes(max_l: usize) -> usize {
        (0..=2 * max_l + 1)
            .map(|l| {
                let n = cumulative_cart_count(l);
                (n - 1) * std::mem::size_of::<VrrStep>() + n * std::mem::size_of::<usize>()
            })
            .sum()
    }

    pub(crate) fn storage_bytes(&self) -> usize {
        fn bytes<T>(v: &Vec<T>) -> usize {
            v.capacity() * std::mem::size_of::<T>()
        }
        std::mem::size_of::<Self>()
            + bytes(&self.prims)
            + bytes(&self.hrr)
            + self.hrr.iter().map(bytes).sum::<usize>()
    }

    /// Precompute the pair data for shells `(la, A)` and `(lb, B)` whose
    /// surviving primitive pairs are given as `(α, β, scale)` triples, where
    /// `scale` is the product of the two primitives' effective contraction
    /// coefficients. The output block of [`GridCoulombPair::eval_into`] is
    /// row-major `n_cart(la) × n_cart(lb)`.
    ///
    /// # Panics
    /// If `la + lb` exceeds the engine's validated range (`la, lb ≤ MAX_L`
    /// each is the caller's contract, as for the other OS entry points).
    #[must_use]
    pub fn new(la: usize, lb: usize, a: Vec3, b: Vec3, prim_pairs: &[(f64, f64, f64)]) -> Self {
        let total_l = la + lb;
        let schedule = GridRecurrence::get(total_l);
        // HRR collapsed to per-(ia, ib) linear combinations over Θ⁰ triples.
        let ab = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let comps_a = cart_components(la);
        let comps_b = cart_components(lb);
        let mut hrr = Vec::with_capacity(comps_a.len() * comps_b.len());
        for ca in comps_a {
            for cb in comps_b {
                let mut acc_map: HashMap<[u8; 3], f64> = HashMap::new();
                hrr_expand(
                    [ca[0] as u8, ca[1] as u8, ca[2] as u8],
                    [cb[0] as u8, cb[1] as u8, cb[2] as u8],
                    1.0,
                    ab,
                    &mut acc_map,
                );
                let mut terms: Vec<(usize, f64)> = acc_map
                    .into_iter()
                    .map(|(t, c)| (nuclear_addr(t), c))
                    .collect();
                terms.sort_unstable_by_key(|&(i, _)| i);
                hrr.push(terms);
            }
        }
        // Gaussian-product data per primitive pair (the point-independent half
        // of `nuclear_into`).
        let prims = prim_pairs
            .iter()
            .map(|&(alpha, beta, scale)| {
                let pair = make_pair(alpha, a, beta, b);
                let pa = [
                    pair.p_center[0] - a[0],
                    pair.p_center[1] - a[1],
                    pair.p_center[2] - a[2],
                ];
                let pref =
                    scale * 2.0 * std::f64::consts::PI / pair.p * (-pair.mu * pair.ab2).exp();
                (pair.p, pair.one_over_2p, pair.p_center, pa, pref)
            })
            .collect();
        GridCoulombPair {
            total_l,
            prims,
            plan: &schedule.plan,
            ladder_offs: &schedule.ladder_offs,
            ladder_len: schedule.ladder_len,
            hrr,
            na: n_cart(la),
            nb: n_cart(lb),
        }
    }

    /// Evaluate the **positive-kernel** block `⟨a| 1/|r−C| |b⟩` for one point
    /// `C` into `out` (row-major `n_cart(la) × n_cart(lb)`, every element
    /// *assigned*). Only point-dependent work runs here; see the type docs.
    ///
    /// # Panics
    /// If `out.len() < n_cart(la) · n_cart(lb)`.
    pub fn eval_into(&self, c: Vec3, scratch: &mut GridCoulombScratch, out: &mut [f64]) {
        self.eval_kernel_into(c, None, scratch, out);
    }

    /// Like [`GridCoulombPair::eval_into`] but for the **long-range** kernel
    /// `erf(ω·|r−C|)/|r−C|`: the attenuation enters only through the 0th-order
    /// kernel, `F_m(T) → F_m^ω(T) = s^{m+1/2}·F_m(sT)` with `s = ω²/(p+ω²)`
    /// (`p` the pair total exponent — the point charge is the zero-width limit
    /// of the second charge distribution, so `ρ → p`), realized by
    /// [`boys_array_erf`]; the VRR/HRR structure is unchanged (Gill & Adamson,
    /// CPL **261**, 105 (1996); Ahlrichs, PCCP **8**, 3072 (2006)).
    ///
    /// The caller validates `omega` (finite, `> 0`); [`GridCoulombPair::eval_into`]
    /// is the `ω → ∞` (Coulomb) path and is **not** routed through this method.
    ///
    /// # Panics
    /// If `out.len() < n_cart(la) · n_cart(lb)`.
    pub fn eval_erf_into(
        &self,
        c: Vec3,
        omega: f64,
        scratch: &mut GridCoulombScratch,
        out: &mut [f64],
    ) {
        self.eval_kernel_into(c, Some(omega), scratch, out);
    }

    /// Evaluate complementary short-range `erfc(ω|r−C|)/|r−C|` into `out`.
    pub fn eval_erfc_into(
        &self,
        c: Vec3,
        omega: f64,
        scratch: &mut GridCoulombScratch,
        out: &mut [f64],
    ) {
        let l = self.total_l;
        if scratch.fm.len() < l + 1 {
            scratch.fm.resize(l + 1, 0.0);
        }
        if scratch.ladder.len() < self.ladder_len {
            scratch.ladder.resize(self.ladder_len, 0.0);
        }
        if scratch.theta0.len() < self.ladder_offs.len() {
            scratch.theta0.resize(self.ladder_offs.len(), 0.0);
        }
        scratch.theta0[..self.ladder_offs.len()].fill(0.0);
        for &(p, one_over_2p, p_center, pa, pref) in &self.prims {
            let pc = [p_center[0] - c[0], p_center[1] - c[1], p_center[2] - c[2]];
            let u = p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
            boys_array_erfc(l, u, p, omega, &mut scratch.fm);
            let ladder = &mut scratch.ladder;
            for (slot, &f) in ladder.iter_mut().zip(&scratch.fm[..=l]) {
                *slot = pref * f;
            }
            for step in self.plan {
                for m in 0..step.m_count {
                    let mut v = pa[step.dir] * ladder[step.src + m]
                        - pc[step.dir] * ladder[step.src + m + 1];
                    if step.src2 != usize::MAX {
                        v += step.a_i
                            * one_over_2p
                            * (ladder[step.src2 + m] - ladder[step.src2 + m + 1]);
                    }
                    ladder[step.dst + m] = v;
                }
            }
            for (th, &off) in scratch.theta0.iter_mut().zip(self.ladder_offs) {
                *th += ladder[off];
            }
        }
        self.combine_auxiliary(scratch, out);
    }

    /// Shared point-evaluation body: `omega = None` is the Coulomb kernel
    /// (bit-identical to the pre-kernel implementation — the only branch is
    /// the Boys-ladder call), `Some(ω)` the erf-attenuated one.
    fn eval_kernel_into(
        &self,
        c: Vec3,
        omega: Option<f64>,
        scratch: &mut GridCoulombScratch,
        out: &mut [f64],
    ) {
        self.eval_auxiliary(c, omega, scratch);
        self.combine_auxiliary(scratch, out);
    }

    pub(crate) fn weighted_into(
        &self,
        c: Vec3,
        weights: [f64; 2],
        omega: f64,
        scratch: &mut GridCoulombScratch,
        out: &mut [f64],
    ) {
        self.weighted_auxiliary(c, weights, omega, scratch);
        self.combine_auxiliary(scratch, out);
    }

    fn combine_auxiliary(&self, scratch: &GridCoulombScratch, out: &mut [f64]) {
        for (slot, terms) in out[..self.na * self.nb].iter_mut().zip(&self.hrr) {
            let mut v = 0.0;
            for &(t, coef) in terms {
                v += coef * scratch.theta0[t];
            }
            *slot = v;
        }
    }

    fn eval_auxiliary(&self, c: Vec3, omega: Option<f64>, scratch: &mut GridCoulombScratch) {
        let weights = if omega.is_some() { [0., 1.] } else { [1., 0.] };
        self.weighted_auxiliary(c, weights, omega.unwrap_or(0.), scratch);
    }

    fn weighted_auxiliary(
        &self,
        c: Vec3,
        weights: [f64; 2],
        omega: f64,
        scratch: &mut GridCoulombScratch,
    ) {
        let l = self.total_l;
        if weights[0] != 0. && weights[1] != 0. {
            scratch.attenuated.resize(l + 1, 0.);
        }
        if scratch.fm.len() < l + 1 {
            scratch.fm.resize(l + 1, 0.0);
        }
        if scratch.ladder.len() < self.ladder_len {
            scratch.ladder.resize(self.ladder_len, 0.0);
        }
        if scratch.theta0.len() < self.ladder_offs.len() {
            scratch.theta0.resize(self.ladder_offs.len(), 0.0);
        }
        scratch.theta0[..self.ladder_offs.len()].fill(0.0);
        for &(p, one_over_2p, p_center, pa, pref) in &self.prims {
            let pc = [p_center[0] - c[0], p_center[1] - c[1], p_center[2] - c[2]];
            let u = p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]);
            // Both kernels use the same linear recurrence after the Boys seeds.
            if weights[0] != 0. {
                boys_array(l, u, &mut scratch.fm);
                if weights[1] != 0. {
                    boys_array_erf(l, u, p, omega, &mut scratch.attenuated);
                    for (v, lr) in scratch.fm[..=l].iter_mut().zip(&scratch.attenuated) {
                        *v = weights[0] * *v + weights[1] * lr;
                    }
                } else if weights[0] != 1. {
                    scratch.fm[..=l].iter_mut().for_each(|v| *v *= weights[0]);
                }
            } else if weights[1] != 0. {
                boys_array_erf(l, u, p, omega, &mut scratch.fm);
                if weights[1] != 1. {
                    scratch.fm[..=l].iter_mut().for_each(|v| *v *= weights[1]);
                }
            } else {
                scratch.fm[..=l].fill(0.);
            }

            let ladder = &mut scratch.ladder;
            for (slot, &f) in ladder.iter_mut().zip(&scratch.fm[..=l]) {
                *slot = pref * f;
            }
            for step in self.plan {
                for m in 0..step.m_count {
                    let mut v = pa[step.dir] * ladder[step.src + m]
                        - pc[step.dir] * ladder[step.src + m + 1];
                    if step.src2 != usize::MAX {
                        v += step.a_i
                            * one_over_2p
                            * (ladder[step.src2 + m] - ladder[step.src2 + m + 1]);
                    }
                    ladder[step.dst + m] = v;
                }
            }
            for (th, &off) in scratch.theta0.iter_mut().zip(self.ladder_offs) {
                *th += ladder[off];
            }
        }
    }

    /// Share the primitive geometry and recurrence schedule across four grid points.
    pub(crate) fn weighted_four(
        &self,
        points: [Vec3; 4],
        weights: [f64; 2],
        omega: f64,
        ladder: &mut Vec<[f64; 4]>,
        theta: &mut Vec<[f64; 4]>,
        out: &mut Vec<[f64; 4]>,
    ) {
        ladder.resize(self.ladder_len, [0.; 4]);
        theta.resize(self.ladder_offs.len(), [0.; 4]);
        theta.fill([0.; 4]);
        for prim in 0..self.prims.len() {
            self.primitive_four(prim, points, weights, omega, ladder);
            for (row, &off) in theta.iter_mut().zip(self.ladder_offs) {
                for k in 0..4 {
                    row[k] += ladder[off][k];
                }
            }
        }
        out.resize(self.hrr.len(), [0.; 4]);
        for (row, terms) in out.iter_mut().zip(&self.hrr) {
            *row = [0.; 4];
            for &(idx, h) in terms {
                for k in 0..4 {
                    row[k] += h * theta[idx][k];
                }
            }
        }
    }

    #[cfg(feature = "pcm")]
    pub(crate) fn eval_four_erf(
        &self,
        points: [Vec3; 4],
        omegas: [f64; 4],
        ladder: &mut Vec<[f64; 4]>,
        theta: &mut Vec<[f64; 4]>,
        out: &mut Vec<[f64; 4]>,
    ) {
        ladder.resize(self.ladder_len, [0.; 4]);
        theta.resize(self.ladder_offs.len(), [0.; 4]);
        theta.fill([0.; 4]);
        for prim in 0..self.prims.len() {
            self.primitive_four_erf(prim, points, omegas, ladder);
            for (row, &off) in theta.iter_mut().zip(self.ladder_offs) {
                for k in 0..4 {
                    row[k] += ladder[off][k];
                }
            }
        }
        out.resize(self.hrr.len(), [0.; 4]);
        for (row, terms) in out.iter_mut().zip(&self.hrr) {
            *row = [0.; 4];
            for &(idx, h) in terms {
                for k in 0..4 {
                    row[k] += h * theta[idx][k];
                }
            }
        }
    }

    #[cfg(feature = "pcm")]
    pub(crate) fn primitive_four_erf(
        &self,
        prim: usize,
        points: [Vec3; 4],
        omegas: [f64; 4],
        ladder: &mut [[f64; 4]],
    ) {
        use crate::math::boys::boys_array4;
        let l = self.total_l;
        let (p, inverse, center, pa, pref) = self.prims[prim];
        let mut lr = [[0.; 4]; 2 * MAX_L + 3];
        let pc: [[f64; 4]; 3] = std::array::from_fn(|k| points.map(|r| center[k] - r[k]));
        let t: [f64; 4] = std::array::from_fn(|k| {
            p * (pc[0][k] * pc[0][k] + pc[1][k] * pc[1][k] + pc[2][k] * pc[2][k])
        });
        let s = omegas.map(|w| w * w / (p + w * w));
        boys_array4(l, std::array::from_fn(|k| s[k] * t[k]), &mut lr);
        let mut factor = s.map(f64::sqrt);
        for (row, attenuated) in ladder[..=l].iter_mut().zip(&lr) {
            for k in 0..4 {
                row[k] = pref * (attenuated[k] * factor[k]);
                factor[k] *= s[k];
            }
        }
        self.advance_ladder_four(inverse, pa, &pc, ladder);
    }

    #[inline]
    fn advance_ladder_four(
        &self,
        inverse: f64,
        pa: Vec3,
        pc: &[[f64; 4]; 3],
        ladder: &mut [[f64; 4]],
    ) {
        for step in self.plan {
            let step_factor = step.a_i * inverse;
            for m in 0..step.m_count {
                let lo = ladder[step.src + m];
                let hi = ladder[step.src + m + 1];
                let mut v = std::array::from_fn(|k| pa[step.dir] * lo[k] - pc[step.dir][k] * hi[k]);
                if step.src2 != usize::MAX {
                    let low = ladder[step.src2 + m];
                    let high = ladder[step.src2 + m + 1];
                    for k in 0..4 {
                        v[k] += step_factor * (low[k] - high[k]);
                    }
                }
                ladder[step.dst + m] = v;
            }
        }
    }

    fn primitive_four(
        &self,
        prim: usize,
        points: [Vec3; 4],
        weights: [f64; 2],
        omega: f64,
        ladder: &mut [[f64; 4]],
    ) {
        use crate::math::boys::boys_array4;
        let l = self.total_l;
        let (p, inverse, center, pa, pref) = self.prims[prim];
        let mut lr = [[0.; 4]; 2 * MAX_L + 1];
        let pc: [[f64; 4]; 3] = std::array::from_fn(|k| points.map(|r| center[k] - r[k]));
        let t: [f64; 4] = std::array::from_fn(|k| {
            p * (pc[0][k] * pc[0][k] + pc[1][k] * pc[1][k] + pc[2][k] * pc[2][k])
        });
        if weights[0] != 0. {
            boys_array4(l, t, ladder);
        } else {
            ladder[..=l].fill([0.; 4]);
        }
        let s = if weights[1] != 0. {
            omega * omega / (p + omega * omega)
        } else {
            0.
        };
        if weights[1] != 0. {
            boys_array4(l, t.map(|v| v * s), &mut lr);
        }
        let mut scale = weights[1] * s.sqrt();
        for (row, attenuated) in ladder[..=l].iter_mut().zip(&lr) {
            for k in 0..4 {
                row[k] = pref * (weights[0] * row[k] + scale * attenuated[k]);
            }
            scale *= s;
        }
        self.advance_ladder_four(inverse, pa, &pc, ladder);
    }

    /// Fold both shell transforms into the geometry-dependent HRR coefficients.
    pub(crate) fn transform_outputs(&mut self, a: &crate::shell::Shell, b: &crate::shell::Shell) {
        let ta = crate::spherical::shell_transform_ref(a);
        let tb = crate::spherical::shell_transform_ref(b);
        if ta.is_none() && tb.is_none() {
            return;
        }
        let mut functions = Vec::with_capacity(a.n_func() * b.n_func());
        let mut coeff = vec![0.; self.ladder_offs.len()];
        for i in 0..a.n_func() {
            for j in 0..b.n_func() {
                coeff.fill(0.);
                for u in 0..self.na {
                    let x = ta.map_or(f64::from(i == u), |t| t[i * self.na + u]);
                    if x == 0. {
                        continue;
                    }
                    for v in 0..self.nb {
                        let y = tb.map_or(f64::from(j == v), |t| t[j * self.nb + v]);
                        if y == 0. {
                            continue;
                        }
                        for &(k, h) in &self.hrr[u * self.nb + v] {
                            coeff[k] += x * y * h;
                        }
                    }
                }
                functions.push(
                    coeff
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, h)| h != 0.)
                        .collect(),
                );
            }
        }
        self.hrr = functions;
        self.na = a.n_func();
        self.nb = b.n_func();
    }

    /// The output block dimensions `(n_cart(la), n_cart(lb))`.
    #[must_use]
    pub fn dims(&self) -> (usize, usize) {
        (self.na, self.nb)
    }
}

/// Expand the HRR `(a, b) = (a+1_j, b−1_j) + (A−B)_j (a, b−1_j)` down to `b = 0`,
/// accumulating the geometry-only coefficients of each base triple `Θ⁰(t, 0)`.
fn hrr_expand(a: [u8; 3], b: [u8; 3], coef: f64, ab: Vec3, acc: &mut HashMap<[u8; 3], f64>) {
    if b == [0, 0, 0] {
        *acc.entry(a).or_insert(0.0) += coef;
        return;
    }
    let j = if b[0] > 0 {
        0
    } else if b[1] > 0 {
        1
    } else {
        2
    };
    let mut b_low = b;
    b_low[j] -= 1;
    let mut a_up = a;
    a_up[j] += 1;
    hrr_expand(a_up, b_low, coef, ab, acc);
    let shifted = coef * ab[j];
    if shifted != 0. {
        hrr_expand(a, b_low, shifted, ab, acc);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::norm::cart_norm;

    const PI: f64 = std::f64::consts::PI;

    fn norm_s(alpha: f64) -> f64 {
        cart_norm(alpha, 0, 0, 0)
    }

    #[test]
    fn s_s_overlap_matches_analytic() {
        // Normalized s|s overlap between two centres.
        let (a, b) = (1.2, 0.8);
        let ca = [0.0, 0.0, 0.0];
        let cb = [0.0, 0.0, 1.3];
        let mut out = [0.0];
        let scale = norm_s(a) * norm_s(b);
        overlap_into(Prim::new(a, ca, 0), Prim::new(b, cb, 0), scale, &mut out);

        let p = a + b;
        let mu = a * b / p;
        let r2 = 1.3_f64.powi(2);
        let raw = (PI / p).powf(1.5) * (-mu * r2).exp();
        let expected = norm_s(a) * norm_s(b) * raw;
        assert!(
            (out[0] - expected).abs() < 1e-13,
            "{} vs {}",
            out[0],
            expected
        );
    }

    #[test]
    fn same_center_normalized_s_overlap_is_one() {
        let a = 0.9;
        let c = [0.2, -0.4, 0.5];
        let mut out = [0.0];
        overlap_into(
            Prim::new(a, c, 0),
            Prim::new(a, c, 0),
            norm_s(a) * norm_s(a),
            &mut out,
        );
        assert!((out[0] - 1.0).abs() < 1e-13, "{}", out[0]);
    }

    #[test]
    fn s_s_kinetic_matches_analytic() {
        // T_ss = μ(3 - 2μR²) S_ss  (for unnormalized primitives).
        let (a, b) = (1.1, 0.7);
        let ca = [0.0, 0.0, 0.0];
        let cb = [0.0, 0.6, 0.0];
        let mut t = [0.0];
        kinetic_into(Prim::new(a, ca, 0), Prim::new(b, cb, 0), 1.0, &mut t);

        let p = a + b;
        let mu = a * b / p;
        let r2 = 0.6_f64.powi(2);
        let s_ss = (PI / p).powf(1.5) * (-mu * r2).exp();
        let expected = mu * (3.0 - 2.0 * mu * r2) * s_ss;
        assert!((t[0] - expected).abs() < 1e-13, "{} vs {}", t[0], expected);
    }

    /// The PySCF-shaped core-gradient consumer contracts `int1e_ipkin` with
    /// the AO density. The scalar entry must remain identical to the unchanged
    /// component-major materialized kernel.
    #[test]
    fn contracted_kinetic_gradient_matches_materialized_kernel() {
        let a = Prim::new(1.1, [0.1, -0.2, 0.3], 1);
        let b = Prim::new(0.7, [-0.4, 0.5, -0.1], 2);
        let ncart = n_cart(a.l) * n_cart(b.l);
        let density = (0..ncart)
            .map(|index| (index as f64 + 0.25).sin())
            .collect::<Vec<_>>();
        let mut block = vec![0.0; 3 * ncart];
        kinetic_grad_bra_into(a, b, -0.37, &mut block, &mut Grad1eScratch::default());
        let expected: [f64; 3] = std::array::from_fn(|axis| {
            density
                .iter()
                .zip(&block[axis * ncart..(axis + 1) * ncart])
                .map(|(d, value)| d * value)
                .sum::<f64>()
        });

        let mut actual = [0.0; 3];
        kinetic_grad_bra_contract(
            a,
            b,
            -0.37,
            &density,
            &mut actual,
            &mut Grad1eScratch::default(),
        );
        for axis in 0..3 {
            assert!(
                (actual[axis] - expected[axis]).abs() < 1.0e-13,
                "axis {axis}: contracted {} != materialized {}",
                actual[axis],
                expected[axis]
            );
        }
    }

    #[test]
    fn nuclear_s_s_matches_analytic() {
        // (s|1/r_C|s) = (2π/p) e^{-μR²} F_0(p|P-C|²)  (unnormalized).
        use crate::math::boys::boys;
        let (a, b) = (1.3, 0.9);
        let ca = [0.0, 0.0, 0.0];
        let cb = [0.0, 0.0, 1.0];
        let c = [0.0, 0.0, 0.4];
        let mut v = [0.0];
        // charge Z = 1 → integrand is -(1)·(s|1/r|s); compare magnitude.
        nuclear_into(
            Prim::new(a, ca, 0),
            Prim::new(b, cb, 0),
            &[(c, 1.0)],
            1.0,
            &mut v,
        );

        let p = a + b;
        let mu = a * b / p;
        let pcenter = (a * 0.0 + b * 1.0) / p;
        let r2 = 1.0_f64.powi(2);
        let pc2 = (pcenter - 0.4).powi(2);
        let expected = -(2.0 * PI / p) * (-mu * r2).exp() * boys(0, p * pc2);
        assert!((v[0] - expected).abs() < 1e-13, "{} vs {}", v[0], expected);
    }

    #[test]
    fn dense_nuclear_address_is_bijective_through_derivative_limit() {
        let mut seen = vec![false; cumulative_cart_count(2 * MAX_L)];
        for degree in 0..=2 * MAX_L {
            for component in cart_components(degree) {
                let address =
                    nuclear_addr([component[0] as u8, component[1] as u8, component[2] as u8]);
                assert!(!seen[address], "duplicate dense address {address}");
                seen[address] = true;
            }
        }
        assert!(seen.into_iter().all(|present| present));
    }

    #[test]
    fn dense_hrr_address_is_bijective_through_derivative_limit() {
        for total_degree in 1..=2 * MAX_L {
            let max_b = total_degree.min(MAX_L);
            let mut seen = vec![false; nuclear_hrr_cache_len(total_degree, max_b)];
            for b_degree in 1..=max_b {
                for a_degree in 0..=total_degree - b_degree {
                    for &a in cart_components(a_degree) {
                        for &b in cart_components(b_degree) {
                            let address = nuclear_hrr_addr(a, b, total_degree);
                            assert!(!seen[address], "duplicate HRR address {address}");
                            seen[address] = true;
                        }
                    }
                }
            }
            assert!(seen.into_iter().all(|present| present));
        }
    }

    /// `⟨a|O|b⟩` blocks must satisfy `block(la,lb) == block(lb,la)^T` for any
    /// symmetric one-electron operator. Exercises higher-`l` Cartesian indexing
    /// (the s-only analytic tests above cannot). Validated here for overlap,
    /// kinetic, and nuclear at p and d.
    #[test]
    fn blocks_are_transpose_symmetric() {
        let pa = Prim::new(1.4, [0.1, 0.0, -0.2], 0);
        let pb = Prim::new(0.6, [0.0, 0.5, 0.3], 0);
        let charges = [([0.2, -0.1, 0.4], 3.0), ([-0.3, 0.2, 0.0], 1.0)];

        for (la, lb) in [(1, 0), (1, 1), (2, 1), (2, 2)] {
            let a = Prim { l: la, ..pa };
            let b = Prim { l: lb, ..pb };
            let (na, nb) = (n_cart(la), n_cart(lb));

            for kind in 0..3 {
                let mut fwd = vec![0.0; na * nb];
                let mut rev = vec![0.0; nb * na];
                match kind {
                    0 => {
                        overlap_into(a, b, 1.0, &mut fwd);
                        overlap_into(b, a, 1.0, &mut rev);
                    }
                    1 => {
                        kinetic_into(a, b, 1.0, &mut fwd);
                        kinetic_into(b, a, 1.0, &mut rev);
                    }
                    _ => {
                        nuclear_into(a, b, &charges, 1.0, &mut fwd);
                        nuclear_into(b, a, &charges, 1.0, &mut rev);
                    }
                }
                for i in 0..na {
                    for j in 0..nb {
                        let f = fwd[i * nb + j];
                        let r = rev[j * na + i];
                        assert!(
                            (f - r).abs() < 1e-12 * f.abs().max(1.0),
                            "kind={kind} (la={la},lb={lb}) [{i},{j}]: {f} vs {r}"
                        );
                    }
                }
            }
        }
    }

    /// [`GridCoulombPair`] must reproduce the per-point positive Coulomb block
    /// `−1 ×` [`nuclear_into`] with a unit charge, primitive pair by primitive
    /// pair, across mixed angular momenta (independent code path: dense OS
    /// ladder + recursive HRR vs flat plan + collapsed linear combination).
    #[test]
    fn grid_hessian_schedule() {
        let degree = 2 * MAX_L + 2;
        let schedule = GridRecurrence::get(degree);
        let last = nuclear_addr([0, 0, degree as u8]);
        assert_eq!(schedule.ladder_offs[last] + 1, schedule.ladder_len);
        assert_eq!(
            schedule.plan.last().unwrap().dst,
            schedule.ladder_offs[last]
        );
    }

    #[test]
    fn grid_pair_matches_negated_nuclear() {
        let a_c = [0.1, -0.3, 0.2];
        let b_c = [-0.4, 0.5, 0.7];
        let prim_pairs = [(1.3, 0.9, 0.8), (0.5, 0.9, -0.4), (1.3, 0.3, 1.1)];
        let points = [[0.3, 0.2, -0.5], [-1.0, 0.4, 0.9], [0.1, -0.3, 0.2]];
        for (la, lb) in [(0, 0), (1, 0), (2, 1), (3, 2), (4, 4)] {
            let pair = GridCoulombPair::new(la, lb, a_c, b_c, &prim_pairs);
            let (na, nb) = pair.dims();
            let mut scratch = GridCoulombScratch::default();
            let mut got = vec![0.0; na * nb];
            for &c in &points {
                pair.eval_into(c, &mut scratch, &mut got);
                let mut reference = vec![0.0; na * nb];
                for &(alpha, beta, scale) in &prim_pairs {
                    nuclear_into(
                        Prim::new(alpha, a_c, la),
                        Prim::new(beta, b_c, lb),
                        &[(c, 1.0)],
                        scale,
                        &mut reference,
                    );
                }
                let peak = reference.iter().fold(0.0_f64, |m, &x| m.max(x.abs()));
                for (idx, (&g, &r)) in got.iter().zip(&reference).enumerate() {
                    let want = -r; // positive kernel vs the −Z attraction sign
                    assert!(
                        (g - want).abs() <= 1e-12 * want.abs().max(1e-3 * peak),
                        "(la={la},lb={lb}) elem {idx}: {g} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn dipole_same_center_s_is_position_times_overlap() {
        // ⟨s| (r-O) |s⟩ with both functions at center R: equals (R-O)·⟨s|s⟩.
        let a = 1.0;
        let r = [0.3, -0.2, 0.7];
        let o = [0.1, 0.1, 0.1];
        let scale = norm_s(a) * norm_s(a);
        let (mut dx, mut dy, mut dz) = ([0.0], [0.0], [0.0]);
        dipole_into(
            Prim::new(a, r, 0),
            Prim::new(a, r, 0),
            o,
            scale,
            &mut dx,
            &mut dy,
            &mut dz,
        );
        // Overlap is 1 (normalized, same center), so dipole = R - O.
        assert!((dx[0] - (r[0] - o[0])).abs() < 1e-13, "{}", dx[0]);
        assert!((dy[0] - (r[1] - o[1])).abs() < 1e-13, "{}", dy[0]);
        assert!((dz[0] - (r[2] - o[2])).abs() < 1e-13, "{}", dz[0]);
    }
}
