use super::super::{
    addr, big_sizes, cart_index, dec, lower_axis, n_addr, v4_add, v4_mul, v4_scale, v4_sub,
    QuartetHeader4, E_COMP, TRI1, TRI2, TRI3, TRI4, TRI5, TRI6, TRI7, V4,
};

/// Four primitive quartets of the d/f OS VRR (`NE, NF ≤ 6`) in lockstep, one
/// quartet per [`V4`] lane — the 4-wide counterpart of [`vrr_big`]. Bit-identical
/// to [`vrr_big`] per lane (every `f64` widened to a [`V4`]; same expressions,
/// term order, m-ranges and per-lane extraction). Tables carved from the arena
/// `buf` by [`big_sizes`], exactly as in [`vrr_big`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::os_eri) fn vrr_big4<const NE: usize, const NF: usize>(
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
    let s1 = lt;
    let s2 = lt.saturating_sub(1);
    let s3 = lt.saturating_sub(2);
    let s4 = lt.saturating_sub(3);
    let s5 = lt.saturating_sub(4);
    let s6 = lt.saturating_sub(5);
    let (sizes, _total) = big_sizes::<NE, NF>();
    let (ea, r) = buf.split_at_mut(sizes[0]);
    let (eb1, r) = r.split_at_mut(sizes[1]);
    let (eb2, r) = r.split_at_mut(sizes[2]);
    let (eb3, r) = r.split_at_mut(sizes[3]);
    let (eb4, r) = r.split_at_mut(sizes[4]);
    let (eb5, r) = r.split_at_mut(sizes[5]);
    let (eb6, _r) = r.split_at_mut(sizes[6]);
    #[cfg(debug_assertions)]
    {
        for b in [&mut *ea, eb1, eb2, eb3, eb4, eb5, eb6] {
            b.fill([f64::NAN; 4]);
        }
    }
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

    // Phase A — bra ladder.
    if NE >= 1 {
        for te in TRI1.iter() {
            let i = lower_axis(*te);
            let dst = addr(*te) * sa;
            for m in 0..=(lt - 1) {
                ea[dst + m] = v4_add(v4_mul(pa[i], ea[m]), v4_mul(wp[i], ea[m + 1]));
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

    // Phase B — ket raise.
    if NF >= 1 {
        for (fw, tf) in TRI1.iter().enumerate() {
            let j = lower_axis(*tf);
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = v4_scale(te[j] as f64, inv_2pq);
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                for m in 0..=(NF - 1) {
                    let mut v = v4_add(
                        v4_mul(qcen[j], ea[ae * sa + m]),
                        v4_mul(wq[j], ea[ae * sa + m + 1]),
                    );
                    if has_cross {
                        v = v4_add(v, v4_mul(cross_coef, ea[cs * sa + m + 1]));
                    }
                    eb1[(ae * 3 + fw) * s1 + m] = v;
                }
            }
        }
    }
    if NF >= 2 {
        for (fw, tf) in TRI2.iter().enumerate() {
            let j = lower_axis(*tf);
            let lf1 = cart_index(dec(*tf, j));
            let has2 = tf[j] >= 2;
            let coef2 = v4_scale((tf[j] - 1) as f64, inv_2q);
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = v4_scale(te[j] as f64, inv_2pq);
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                for m in 0..=(NF - 2) {
                    let mut v = v4_add(
                        v4_mul(qcen[j], eb1[(ae * 3 + lf1) * s1 + m]),
                        v4_mul(wq[j], eb1[(ae * 3 + lf1) * s1 + m + 1]),
                    );
                    if has2 {
                        v = v4_add(
                            v,
                            v4_mul(
                                coef2,
                                v4_sub(ea[ae * sa + m], v4_mul(p_over_pq, ea[ae * sa + m + 1])),
                            ),
                        );
                    }
                    if has_cross {
                        v = v4_add(v, v4_mul(cross_coef, eb1[(cs * 3 + lf1) * s1 + m + 1]));
                    }
                    eb2[(ae * 6 + fw) * s2 + m] = v;
                }
            }
        }
    }
    if NF >= 3 {
        big_ket_degree4(
            &TRI3,
            NF - 3,
            10,
            6,
            3,
            s3,
            s2,
            s1,
            inv_2q,
            inv_2pq,
            p_over_pq,
            qcen,
            wq,
            n_e,
            eb2,
            eb1,
            eb3,
        );
    }
    if NF >= 4 {
        big_ket_degree4(
            &TRI4,
            NF - 4,
            15,
            10,
            6,
            s4,
            s3,
            s2,
            inv_2q,
            inv_2pq,
            p_over_pq,
            qcen,
            wq,
            n_e,
            eb3,
            eb2,
            eb4,
        );
    }
    if NF >= 5 {
        big_ket_degree4(
            &TRI5,
            NF - 5,
            21,
            15,
            10,
            s5,
            s4,
            s3,
            inv_2q,
            inv_2pq,
            p_over_pq,
            qcen,
            wq,
            n_e,
            eb4,
            eb3,
            eb5,
        );
    }
    if NF >= 6 {
        big_ket_degree4(
            &TRI6,
            NF - 6,
            28,
            21,
            15,
            s6,
            s5,
            s4,
            inv_2q,
            inv_2pq,
            p_over_pq,
            qcen,
            wq,
            n_e,
            eb5,
            eb4,
            eb6,
        );
    }
}

/// 4-lane counterpart of [`big_bra_degree`] (Phase A degrees 2..7), widened to
/// [`V4`].
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(in super::super) fn big_bra_degree4(
    tri: &[[usize; 3]],
    mtop: usize,
    sa: usize,
    pa: &[V4; 3],
    wp: &[V4; 3],
    q_over_pq: V4,
    inv_2p: V4,
    ea: &mut [V4],
) {
    for te in tri.iter() {
        let i = lower_axis(*te);
        let s1a = addr(dec(*te, i));
        let has2 = te[i] >= 2;
        let coef2 = v4_scale((te[i] - 1) as f64, inv_2p);
        let s2a = if has2 { addr(dec(dec(*te, i), i)) } else { 0 };
        let dst = addr(*te) * sa;
        for m in 0..=mtop {
            let mut v = v4_add(
                v4_mul(pa[i], ea[s1a * sa + m]),
                v4_mul(wp[i], ea[s1a * sa + m + 1]),
            );
            if has2 {
                v = v4_add(
                    v,
                    v4_mul(
                        coef2,
                        v4_sub(ea[s2a * sa + m], v4_mul(q_over_pq, ea[s2a * sa + m + 1])),
                    ),
                );
            }
            ea[dst + m] = v;
        }
    }
}

/// 4-lane counterpart of [`big_ket_degree`] (Phase B degrees `k ≥ 3`), widened to
/// [`V4`]. Extraction is separate so this recurrence is shared by every sink.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn big_ket_degree4(
    tri: &[[usize; 3]],
    mtop: usize,
    nck: usize,
    nck1: usize,
    nck2: usize,
    sk: usize,
    sk1: usize,
    sk2: usize,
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
        for ae in 0..n_e {
            let (te, _) = E_COMP[ae];
            let has_cross = te[j] >= 1;
            let cross_coef = v4_scale(te[j] as f64, inv_2pq);
            let cs = if has_cross { addr(dec(te, j)) } else { 0 };
            for m in 0..=mtop {
                let mut v = v4_add(
                    v4_mul(qcen[j], src1[(ae * nck1 + lf1) * sk1 + m]),
                    v4_mul(wq[j], src1[(ae * nck1 + lf1) * sk1 + m + 1]),
                );
                if has2 {
                    v = v4_add(
                        v,
                        v4_mul(
                            coef2,
                            v4_sub(
                                src2[(ae * nck2 + lf2) * sk2 + m],
                                v4_mul(p_over_pq, src2[(ae * nck2 + lf2) * sk2 + m + 1]),
                            ),
                        ),
                    );
                }
                if has_cross {
                    v = v4_add(v, v4_mul(cross_coef, src1[(cs * nck1 + lf1) * sk1 + m + 1]));
                }
                dst[(ae * nck + fw) * sk + m] = v;
            }
        }
    }
}
