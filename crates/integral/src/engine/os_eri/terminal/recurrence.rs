use super::super::big4::big_bra_degree4;
use super::super::{
    addr, cart_index, dec, lower_axis, n_addr, v4_add, v4_mul, v4_scale, v4_sub, QuartetHeader4,
    E_COMP, TRI1, TRI2, TRI3, TRI4, TRI5, TRI6, TRI7, V4,
};
use super::{terminal_e_base, terminal_sizes};

/// Build one nonterminal auxiliary degree over its exact live bra closure.
///
/// The address bases pack away cumulative bra degrees that cannot reach the
/// requested final shell class. The recurrence expressions and their
/// association remain identical to [`big_ket_degree4`].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn live_ket_degree4(
    tri: &[[usize; 3]],
    mtop: usize,
    nck: usize,
    nck1: usize,
    nck2: usize,
    sk: usize,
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
    src1: &[V4],
    src2: &[V4],
    dst: &mut [V4],
) {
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
            for m in 0..=mtop {
                let mut value = v4_add(
                    v4_mul(qcen[j], src1[((ae - ebase1) * nck1 + lf1) * sk1 + m]),
                    v4_mul(wq[j], src1[((ae - ebase1) * nck1 + lf1) * sk1 + m + 1]),
                );
                if has2 {
                    value = v4_add(
                        value,
                        v4_mul(
                            coef2,
                            v4_sub(
                                src2[((ae - ebase2) * nck2 + lf2) * sk2 + m],
                                v4_mul(p_over_pq, src2[((ae - ebase2) * nck2 + lf2) * sk2 + m + 1]),
                            ),
                        ),
                    );
                }
                if has_cross {
                    value = v4_add(
                        value,
                        v4_mul(cross_coef, src1[((cs - ebase1) * nck1 + lf1) * sk1 + m + 1]),
                    );
                }
                dst[((ae - e_start) * nck + fw) * sk + m] = value;
            }
        }
    }
}

/// Build the shared lower-degree tables for one streamed terminal class.
///
/// This is independent of the consumer type. Keeping it out of line prevents
/// the OS recurrence from being regenerated for every density/auxiliary sink.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn vrr_terminal4_prepare<const NE: usize, const NF: usize, const LA: usize>(
    pa: &[V4; 3],
    qcen: &[V4; 3],
    inv_2p: V4,
    inv_2q: V4,
    hdr: &QuartetHeader4,
    fm: &[V4],
    buf: &mut [V4],
) {
    let lt = NE + NF;
    let n_e = n_addr(NE);
    let sa = lt + 1;
    let s1 = NF;
    let s2 = NF.saturating_sub(1);
    let s3 = NF.saturating_sub(2);
    let (sizes, _) = terminal_sizes::<NE, NF, LA>();
    let (ea, rest) = buf.split_at_mut(sizes[0]);
    let (eb1, rest) = rest.split_at_mut(sizes[1]);
    let (eb2, rest) = rest.split_at_mut(sizes[2]);
    let (eb3, _) = rest.split_at_mut(sizes[3]);
    let QuartetHeader4 {
        wp,
        wq,
        pref,
        inv_2pq,
        q_over_pq,
        p_over_pq,
        scale: _,
        t: _,
    } = *hdr;
    for m in 0..=lt {
        ea[m] = v4_mul(pref, fm[m]);
    }
    if NE >= 1 {
        for te in TRI1.iter() {
            let axis = lower_axis(*te);
            let dst = addr(*te) * sa;
            for m in 0..=(lt - 1) {
                ea[dst + m] = v4_add(v4_mul(pa[axis], ea[m]), v4_mul(wp[axis], ea[m + 1]));
            }
        }
    }
    if NE >= 2 {
        big_bra_degree4(&TRI2, lt - 2, sa, pa, &wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 3 {
        big_bra_degree4(&TRI3, lt - 3, sa, pa, &wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 4 {
        big_bra_degree4(&TRI4, lt - 4, sa, pa, &wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 5 {
        big_bra_degree4(&TRI5, lt - 5, sa, pa, &wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 6 {
        big_bra_degree4(&TRI6, lt - 6, sa, pa, &wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 7 {
        big_bra_degree4(&TRI7, lt - 7, sa, pa, &wp, q_over_pq, inv_2p, ea);
    }
    if NF <= 1 {
        return;
    }

    let ebase1 = terminal_e_base::<LA, NF>(1);
    for (fw, tf) in TRI1.iter().enumerate() {
        let j = lower_axis(*tf);
        for ae in ebase1..n_e {
            let (te, _) = E_COMP[ae];
            let has_cross = te[j] >= 1;
            let cross_coef = v4_scale(te[j] as f64, inv_2pq);
            let cs = if has_cross { addr(dec(te, j)) } else { 0 };
            for m in 0..=(NF - 1) {
                let mut value = v4_add(
                    v4_mul(qcen[j], ea[ae * sa + m]),
                    v4_mul(wq[j], ea[ae * sa + m + 1]),
                );
                if has_cross {
                    value = v4_add(value, v4_mul(cross_coef, ea[cs * sa + m + 1]));
                }
                eb1[((ae - ebase1) * 3 + fw) * s1 + m] = value;
            }
        }
    }
    if NF == 2 {
        return;
    }

    let ebase2 = terminal_e_base::<LA, NF>(2);
    for (fw, tf) in TRI2.iter().enumerate() {
        let j = lower_axis(*tf);
        let f1 = dec(*tf, j);
        let lf1 = cart_index(f1);
        let has2 = tf[j] >= 2;
        let coef2 = v4_scale((tf[j] - 1) as f64, inv_2q);
        for ae in ebase2..n_e {
            let (te, _) = E_COMP[ae];
            let has_cross = te[j] >= 1;
            let cross_coef = v4_scale(te[j] as f64, inv_2pq);
            let cs = if has_cross { addr(dec(te, j)) } else { 0 };
            for m in 0..=(NF - 2) {
                let mut value = v4_add(
                    v4_mul(qcen[j], eb1[((ae - ebase1) * 3 + lf1) * s1 + m]),
                    v4_mul(wq[j], eb1[((ae - ebase1) * 3 + lf1) * s1 + m + 1]),
                );
                if has2 {
                    value = v4_add(
                        value,
                        v4_mul(
                            coef2,
                            v4_sub(ea[ae * sa + m], v4_mul(p_over_pq, ea[ae * sa + m + 1])),
                        ),
                    );
                }
                if has_cross {
                    value = v4_add(
                        value,
                        v4_mul(cross_coef, eb1[((cs - ebase1) * 3 + lf1) * s1 + m + 1]),
                    );
                }
                eb2[((ae - ebase2) * 6 + fw) * s2 + m] = value;
            }
        }
    }
    if NF == 3 {
        return;
    }

    let ebase3 = terminal_e_base::<LA, NF>(3);
    live_ket_degree4(
        &TRI3, 1, 10, 6, 3, s3, s2, s1, ebase3, ebase2, ebase1, inv_2q, inv_2pq, p_over_pq, qcen,
        wq, n_e, eb2, eb1, eb3,
    );
}
