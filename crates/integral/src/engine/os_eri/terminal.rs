use super::{
    addr, boys_array4, cart_index, dec, ensure_len_v4, lower_axis, n_addr, n_cart, norm2, sub,
    tri_below, v4_add, v4_mul, v4_scale, v4_sub, ClassAcc4, PrimPair, QuartetHeader4, E_COMP,
    MAX_L, TRI1, TRI2, TRI3, TRI4, V4,
};

/// Lowest cumulative bra address live at auxiliary degree `K`.
///
/// The final contracted class needs bra degrees `LA..=NE`. Reversing the ket
/// recurrence by one degree can lower the bra degree by at most one through
/// its cross term, so level `K` needs only degrees
/// `LA.saturating_sub(NF - K)..=NE`.
#[inline(always)]
fn terminal_e_base<const LA: usize, const NF: usize>(k: usize) -> usize {
    tri_below(LA.saturating_sub(NF - k))
}

/// Arena layout for one shell-class-specialized streamed recurrence.
///
/// The bra table is cumulative because the bra recurrence itself depends on
/// all lower degrees. Lower auxiliary tables contain only the backward
/// dependency closure of the exact `NF` class, and the exact `NF` layer is
/// sent directly to the pass consumer.
#[inline(always)]
fn terminal_sizes<const NE: usize, const NF: usize, const LA: usize>() -> ([usize; 7], usize) {
    let lt = NE + NF;
    let n_e = n_addr(NE);
    let mut sizes = [0usize; 7];
    sizes[0] = n_e * (lt + 1);
    let mut total = sizes[0];
    for k in 1..NF {
        let live_e = n_e - terminal_e_base::<LA, NF>(k);
        // Only m = 0..=NF-k can reach the final m=0 auxiliary class.
        sizes[k] = live_e * n_cart(k) * (NF + 1 - k);
        total += sizes[k];
    }
    (sizes, total)
}

/// Dispatch the basis-derived streamed RI-J class envelope.
///
/// def2-TZVP orbital shells contain degrees through `f`, hence `NE <= 6`;
/// def2-universal-JFIT contains auxiliary shells through `g`, hence `NF <= 4`.
/// The caller retains the ordinary cumulative-class path as a neutral fallback
/// for bases outside this generated envelope.
pub(super) fn contract_value_class4_specialized_with<A: ClassAcc4>(
    la: usize,
    lb: usize,
    nf: usize,
    bra: [&[PrimPair]; 4],
    ket: [&[PrimPair]; 4],
    acc: &mut A,
    arena: &mut Vec<V4>,
) -> bool {
    macro_rules! class {
        ($module:ident, $la:literal, $lb:literal, $nf:literal) => {
            $module::contract_terminal_class4::<{ $la + $lb }, $nf, $la, _>(bra, ket, acc, arena)
        };
    }
    macro_rules! row {
        ($module:ident, $la:literal, $lb:literal) => {
            match nf {
                0 => class!($module, $la, $lb, 0),
                1 => class!($module, $la, $lb, 1),
                2 => class!($module, $la, $lb, 2),
                3 => class!($module, $la, $lb, 3),
                4 => class!($module, $la, $lb, 4),
                _ => return false,
            }
        };
    }
    match (la, lb) {
        (0, 0) => row!(la0, 0, 0),
        (0, 1) => row!(la0, 0, 1),
        (0, 2) => row!(la0, 0, 2),
        (0, 3) => row!(la0, 0, 3),
        (1, 0) => row!(la1, 1, 0),
        (1, 1) => row!(la1, 1, 1),
        (1, 2) => row!(la1, 1, 2),
        (1, 3) => row!(la1, 1, 3),
        (2, 0) => row!(la2, 2, 0),
        (2, 1) => row!(la2, 2, 1),
        (2, 2) => row!(la2, 2, 2),
        (2, 3) => row!(la2, 2, 3),
        (3, 0) => row!(la3, 3, 0),
        (3, 1) => row!(la3, 3, 1),
        (3, 2) => row!(la3, 3, 2),
        (3, 3) => row!(la3, 3, 3),
        _ => return false,
    }
    true
}

/// Stream the exact auxiliary degree for a first nuclear derivative.
///
/// Raising either orbital centre requires NE = la + lb + 1. The lowest
/// potentially consumed bra degree is la.saturating_sub(1), from the lowered
/// A derivative; B lowering cannot reach a smaller bra degree after HRR.
/// The common terminal driver therefore constructs only that backward degree
/// closure and sends the final auxiliary layer directly to the derivative sink.
/// Higher angular momenta retain the cumulative-class implementation.
pub(super) fn contract_derivative_class4_specialized_with<A: ClassAcc4>(
    la: usize,
    lb: usize,
    nf: usize,
    bra: [&[PrimPair]; 4],
    ket: [&[PrimPair]; 4],
    acc: &mut A,
    arena: &mut Vec<V4>,
) -> bool {
    macro_rules! row {
        ($module:ident, $la:literal, $lb:literal, $first:literal) => {
            match nf {
                0 => $module::contract_terminal_class4::<{ $la + $lb + 1 }, 0, $first, _>(
                    bra, ket, acc, arena,
                ),
                1 => $module::contract_terminal_class4::<{ $la + $lb + 1 }, 1, $first, _>(
                    bra, ket, acc, arena,
                ),
                2 => $module::contract_terminal_class4::<{ $la + $lb + 1 }, 2, $first, _>(
                    bra, ket, acc, arena,
                ),
                3 => $module::contract_terminal_class4::<{ $la + $lb + 1 }, 3, $first, _>(
                    bra, ket, acc, arena,
                ),
                4 => $module::contract_terminal_class4::<{ $la + $lb + 1 }, 4, $first, _>(
                    bra, ket, acc, arena,
                ),
                _ => return false,
            }
        };
    }
    match (la, lb) {
        (0, 0) => row!(la0, 0, 0, 0),
        (0, 1) => row!(la0, 0, 1, 0),
        (0, 2) => row!(la0, 0, 2, 0),
        (0, 3) => row!(la0, 0, 3, 0),
        (1, 0) => row!(la1, 1, 0, 0),
        (1, 1) => row!(la1, 1, 1, 0),
        (1, 2) => row!(la1, 1, 2, 0),
        (1, 3) => row!(la1, 1, 3, 0),
        (2, 0) => row!(la2, 2, 0, 1),
        (2, 1) => row!(la2, 2, 1, 1),
        (2, 2) => row!(la2, 2, 2, 1),
        (2, 3) => row!(la2, 2, 3, 1),
        (3, 0) => row!(la3, 3, 0, 2),
        (3, 1) => row!(la3, 3, 1, 2),
        (3, 2) => row!(la3, 3, 2, 2),
        (3, 3) => row!(la3, 3, 3, 2),
        _ => return false,
    }
    true
}

macro_rules! define_terminal_driver {
    () => {
        // Keep each LA family in its own codegen unit; the dispatcher stays small.
        #[inline(never)]
        pub(super) fn contract_terminal_class4<
            const NE: usize,
            const NF: usize,
            const LA: usize,
            A: ClassAcc4,
        >(
            bra_pairs: [&[PrimPair]; 4],
            ket_pairs: [&[PrimPair]; 4],
            acc: &mut A,
            arena: &mut Vec<V4>,
        ) {
            debug_assert!(A::FINAL_DEGREE_ONLY);
            debug_assert!(NE <= 7 && NF <= 4);
            debug_assert!(LA <= NE);
            let lt = NE + NF;
            let n_bra = bra_pairs[0].len();
            let n_ket = ket_pairs[0].len();
            debug_assert!(bra_pairs.iter().all(|pairs| pairs.len() == n_bra));
            debug_assert!(ket_pairs.iter().all(|pairs| pairs.len() == n_ket));
            let (_sizes, total) = terminal_sizes::<NE, NF, LA>();
            ensure_len_v4(arena, total);
            let buf = &mut arena[..total];
            let mut hdr = QuartetHeader4::default();
            let mut fm = [[0.0f64; 4]; 4 * MAX_L + 1];

            for ib in 0..n_bra {
                let bras = [
                    &bra_pairs[0][ib],
                    &bra_pairs[1][ib],
                    &bra_pairs[2][ib],
                    &bra_pairs[3][ib],
                ];
                let mut pa = [[0.0f64; 4]; 3];
                let mut inv_2p = [0.0f64; 4];
                let mut bra_coef = [0.0f64; 4];
                for (lane, bra) in bras.iter().enumerate() {
                    for (dst, &src) in pa.iter_mut().zip(bra.r1.iter()) {
                        dst[lane] = src;
                    }
                    inv_2p[lane] = bra.inv_2zeta;
                    bra_coef[lane] = bra.c1 * bra.c2;
                }
                for ik in 0..n_ket {
                    let kets = [
                        &ket_pairs[0][ik],
                        &ket_pairs[1][ik],
                        &ket_pairs[2][ik],
                        &ket_pairs[3][ik],
                    ];
                    let mut qcen = [[0.0f64; 4]; 3];
                    let mut inv_2q = [0.0f64; 4];
                    for (lane, (bra, ket)) in bras.iter().zip(kets.iter()).enumerate() {
                        let (p, pc) = (bra.zeta, bra.center);
                        let (q, qc) = (ket.zeta, ket.center);
                        let pq = p + q;
                        let rho = p * q / pq;
                        hdr.t[lane] = rho * norm2(sub(pc, qc));
                        let w = [
                            (p * pc[0] + q * qc[0]) / pq,
                            (p * pc[1] + q * qc[1]) / pq,
                            (p * pc[2] + q * qc[2]) / pq,
                        ];
                        let wp = sub(w, pc);
                        let wq = sub(w, qc);
                        for axis in 0..3 {
                            hdr.wp[axis][lane] = wp[axis];
                            hdr.wq[axis][lane] = wq[axis];
                            qcen[axis][lane] = ket.r1[axis];
                        }
                        use std::f64::consts::PI;
                        hdr.pref[lane] =
                            2.0 * PI * PI * PI.sqrt() / (p * q * pq.sqrt()) * bra.kappa * ket.kappa;
                        hdr.inv_2pq[lane] = 0.5 / pq;
                        hdr.q_over_pq[lane] = q / pq;
                        hdr.p_over_pq[lane] = p / pq;
                        hdr.scale[lane] = (bra_coef[lane] * ket.c1) * ket.c2;
                        inv_2q[lane] = ket.inv_2zeta;
                    }
                    boys_array4(lt, hdr.t, &mut fm[..=lt]);
                    vrr_terminal4_prepare::<NE, NF, LA>(&pa, &qcen, inv_2p, inv_2q, &hdr, &fm, buf);
                    extract_vrr_terminal4::<NE, NF, LA, _>(bras, &qcen, inv_2q, &hdr, buf, acc);
                }
            }
        }
    };
}

mod la0 {
    use super::{
        boys_array4, ensure_len_v4, extract_vrr_terminal4, norm2, sub, terminal_sizes,
        vrr_terminal4_prepare, ClassAcc4, PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_terminal_driver!();
}
mod la1 {
    use super::{
        boys_array4, ensure_len_v4, extract_vrr_terminal4, norm2, sub, terminal_sizes,
        vrr_terminal4_prepare, ClassAcc4, PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_terminal_driver!();
}
mod la2 {
    use super::{
        boys_array4, ensure_len_v4, extract_vrr_terminal4, norm2, sub, terminal_sizes,
        vrr_terminal4_prepare, ClassAcc4, PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_terminal_driver!();
}
mod la3 {
    use super::{
        boys_array4, ensure_len_v4, extract_vrr_terminal4, norm2, sub, terminal_sizes,
        vrr_terminal4_prepare, ClassAcc4, PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_terminal_driver!();
}

/// Build one exact auxiliary degree directly into the streamed consumer.
///
/// `src1` and `src2` are the `k-1` and `k-2` dependency levels. Unlike
/// [`big_ket_degree4`], this computes only `m = 0` and never writes a `k` table.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn terminal_ket_degree4<A: ClassAcc4>(
    tri: &[[usize; 3]],
    nck1: usize,
    nck2: usize,
    sk1: usize,
    sk2: usize,
    e_start: usize,
    ebase1: usize,
    ebase2: usize,
    inv_2q: V4,
    inv_2pq: V4,
    p_over_pq: V4,
    qcen: &[V4; 3],
    wq: [V4; 3],
    n_e: usize,
    n_f: usize,
    cbase: usize,
    scale: V4,
    src1: &[V4],
    src2: &[V4],
    bras: [&PrimPair; 4],
    acc: &mut A,
) {
    debug_assert!(A::FINAL_DEGREE_ONLY);
    for (fw, tf) in tri.iter().enumerate() {
        let j = lower_axis(*tf);
        let f1 = dec(*tf, j);
        let lf1 = cart_index(f1);
        let has2 = tf[j] >= 2;
        let coef2 = v4_scale((tf[j] - 1) as f64, inv_2q);
        let lf2 = if has2 { cart_index(dec(f1, j)) } else { 0 };
        for ae in e_start..n_e {
            let (te, _) = E_COMP[ae];
            let has_cross = te[j] >= 1;
            let cross_coef = v4_scale(te[j] as f64, inv_2pq);
            let cs = if has_cross { addr(dec(te, j)) } else { 0 };
            let mut value = v4_add(
                v4_mul(qcen[j], src1[((ae - ebase1) * nck1 + lf1) * sk1]),
                v4_mul(wq[j], src1[((ae - ebase1) * nck1 + lf1) * sk1 + 1]),
            );
            if has2 {
                value = v4_add(
                    value,
                    v4_mul(
                        coef2,
                        v4_sub(
                            src2[((ae - ebase2) * nck2 + lf2) * sk2],
                            v4_mul(p_over_pq, src2[((ae - ebase2) * nck2 + lf2) * sk2 + 1]),
                        ),
                    ),
                );
            }
            if has_cross {
                value = v4_add(
                    value,
                    v4_mul(cross_coef, src1[((cs - ebase1) * nck1 + lf1) * sk1 + 1]),
                );
            }
            acc.add_final(bras, ae, cbase, fw, n_f, scale, value);
        }
    }
}

mod recurrence;

use recurrence::vrr_terminal4_prepare;

/// Evaluate only the requested final auxiliary degree and feed the selected
/// consumer. Its arithmetic and component order are unchanged from the fused
/// terminal path; only the shared lower recurrence has moved out of line.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn extract_vrr_terminal4<const NE: usize, const NF: usize, const LA: usize, A: ClassAcc4>(
    bras: [&PrimPair; 4],
    qcen: &[V4; 3],
    inv_2q: V4,
    hdr: &QuartetHeader4,
    buf: &[V4],
    acc: &mut A,
) {
    debug_assert!(A::FINAL_DEGREE_ONLY);
    let lt = NE + NF;
    let n_e = n_addr(NE);
    let n_f = n_addr(NF);
    let sa = lt + 1;
    let s1 = NF;
    let s2 = NF.saturating_sub(1);
    let s3 = NF.saturating_sub(2);
    let (sizes, _) = terminal_sizes::<NE, NF, LA>();
    let (ea, rest) = buf.split_at(sizes[0]);
    let (eb1, rest) = rest.split_at(sizes[1]);
    let (eb2, rest) = rest.split_at(sizes[2]);
    let (eb3, _) = rest.split_at(sizes[3]);
    let QuartetHeader4 {
        wq,
        inv_2pq,
        p_over_pq,
        scale,
        ..
    } = *hdr;

    if NF == 0 {
        for ae in terminal_e_base::<LA, NF>(0)..n_e {
            acc.add_final(bras, ae, 0, 0, n_f, scale, ea[ae * sa]);
        }
        return;
    }
    if NF == 1 {
        let e_start = terminal_e_base::<LA, NF>(1);
        for (fw, tf) in TRI1.iter().enumerate() {
            let j = lower_axis(*tf);
            for ae in e_start..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = v4_scale(te[j] as f64, inv_2pq);
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                let mut value =
                    v4_add(v4_mul(qcen[j], ea[ae * sa]), v4_mul(wq[j], ea[ae * sa + 1]));
                if has_cross {
                    value = v4_add(value, v4_mul(cross_coef, ea[cs * sa + 1]));
                }
                acc.add_final(bras, ae, 1, fw, n_f, scale, value);
            }
        }
        return;
    }
    let ebase1 = terminal_e_base::<LA, NF>(1);
    if NF == 2 {
        terminal_ket_degree4(
            &TRI2,
            3,
            1,
            s1,
            sa,
            terminal_e_base::<LA, NF>(2),
            ebase1,
            0,
            inv_2q,
            inv_2pq,
            p_over_pq,
            qcen,
            wq,
            n_e,
            n_f,
            4,
            scale,
            eb1,
            ea,
            bras,
            acc,
        );
        return;
    }
    let ebase2 = terminal_e_base::<LA, NF>(2);
    if NF == 3 {
        terminal_ket_degree4(
            &TRI3,
            6,
            3,
            s2,
            s1,
            terminal_e_base::<LA, NF>(3),
            ebase2,
            ebase1,
            inv_2q,
            inv_2pq,
            p_over_pq,
            qcen,
            wq,
            n_e,
            n_f,
            10,
            scale,
            eb2,
            eb1,
            bras,
            acc,
        );
        return;
    }
    let ebase3 = terminal_e_base::<LA, NF>(3);
    terminal_ket_degree4(
        &TRI4,
        10,
        6,
        s3,
        s2,
        terminal_e_base::<LA, NF>(4),
        ebase3,
        ebase2,
        inv_2q,
        inv_2pq,
        p_over_pq,
        qcen,
        wq,
        n_e,
        n_f,
        20,
        scale,
        eb3,
        eb2,
        bras,
        acc,
    );
}
