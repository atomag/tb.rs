use super::super::{
    addr, big_sizes, cart_index, dec, lower_axis, n_addr, PrimPair, QuartetHeader, Vec3, E_COMP,
    TRI1, TRI2, TRI3, TRI4, TRI5, TRI6, TRI7,
};

/// One primitive quartet of the scalar OS VRR for the ordinary extended
/// classes `NE, NF <= 6`, monomorphized per `(NE, NF)` like [`vrr_small`].
/// [`vrr_big4`] shares these tables and recurrence definitions and extends the
/// derivative bra degree to `NE = 7` while keeping `NF <= 6`. Every loop bound,
/// triple, address, stride, and `has2`/cross branch is a compile-time constant;
/// the tables use the caller's arena slab `buf` laid out by [`big_sizes`].
///
/// **Bit-identical to [`vrr_primitive`]/[`vrr_small`] by construction**: the same
/// recurrence expressions, term order and association, the same backward-liveness
/// `m`-ranges (`m ≤ NF − k` per `f`-level `k`, `m ≤ lt − de` per bra degree), and
/// the same `c_ef[ae·n_f + af] += scale·v` extraction. Guarded by the cross-engine
/// (`os_matches_rys_block_sweep` covers `(dd|ff)` and `(ff|ff)`) and golden tests.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn vrr_big<const NE: usize, const NF: usize>(
    bra: &PrimPair,
    ket: &PrimPair,
    hdr: &QuartetHeader,
    fm: &[f64],
    buf: &mut [f64],
) {
    let lt = NE + NF;
    let n_e = n_addr(NE);
    // Row strides (compile-time constants per instantiation): e-table holds
    // m ∈ 0..=lt; f-level k holds m ∈ 0..=lt−k.
    let sa = lt + 1;
    let s1 = lt;
    let s2 = lt.saturating_sub(1);
    let s3 = lt.saturating_sub(2);
    let s4 = lt.saturating_sub(3);
    let s5 = lt.saturating_sub(4);
    let s6 = lt.saturating_sub(5);

    // Carve the arena slab into the e-table and the per-degree f-levels. Sizes
    // beyond NF are 0 (their `if NF >= k` blocks are compiled out), so the splits
    // hand back empty slices that are never indexed.
    let (sizes, _total) = big_sizes::<NE, NF>();
    let (ea, r) = buf.split_at_mut(sizes[0]);
    let (eb1, r) = r.split_at_mut(sizes[1]);
    let (eb2, r) = r.split_at_mut(sizes[2]);
    let (eb3, r) = r.split_at_mut(sizes[3]);
    let (eb4, r) = r.split_at_mut(sizes[4]);
    let (eb5, r) = r.split_at_mut(sizes[5]);
    let (eb6, _r) = r.split_at_mut(sizes[6]);
    // Debug: poison the reused tables so any out-of-range / stale read surfaces as
    // a NaN in the output (caught by the cross-engine + golden tests).
    #[cfg(debug_assertions)]
    {
        for b in [&mut *ea, eb1, eb2, eb3, eb4, eb5, eb6] {
            b.fill(f64::NAN);
        }
    }

    let pa = bra.r1; // P − A
    let qcen = ket.r1; // Q − C
    let (inv_2p, inv_2q) = (bra.inv_2zeta, ket.inv_2zeta);
    let QuartetHeader {
        wp,
        wq,
        pref,
        inv_2pq,
        q_over_pq,
        p_over_pq,
        scale: _,
        t: _,
    } = *hdr;
    // Base [00|00]^(m) = pref·F_m (e-component addr 0, stride sa → ea[m]).
    for m in 0..=lt {
        ea[m] = pref * fm[m];
    }

    // Phase A — bra ladder: [e0|00]^(m), e-degrees 1..=NE, m ≤ lt − de. The
    // e-component at `addr(te)` lives at `ea[addr(te)·sa + m]`.
    if NE >= 1 {
        for te in TRI1.iter() {
            let i = lower_axis(*te);
            let dst = addr(*te) * sa; // source is [0,0,0] at addr 0; no has2 at degree 1
            for m in 0..=(lt - 1) {
                ea[dst + m] = pa[i] * ea[m] + wp[i] * ea[m + 1];
            }
        }
    }
    if NE >= 2 {
        big_bra_degree(&TRI2, lt - 2, sa, pa, wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 3 {
        big_bra_degree(&TRI3, lt - 3, sa, pa, wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 4 {
        big_bra_degree(&TRI4, lt - 4, sa, pa, wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 5 {
        big_bra_degree(&TRI5, lt - 5, sa, pa, wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 6 {
        big_bra_degree(&TRI6, lt - 6, sa, pa, wp, q_over_pq, inv_2p, ea);
    }
    if NE >= 7 {
        big_bra_degree(&TRI7, lt - 7, sa, pa, wp, q_over_pq, inv_2p, ea);
    }

    // Phase B — ket raise. Per `f`-level `k`, the needed `m`-range is `m ≤ NF − k`
    // (backward liveness), independent of the e-degree — the final level (k = NF)
    // feeds only the m = 0 extraction, and each level below is read at m, m+1 by
    // the next level's raise. f-component `tf` of level k lives at
    // `ebk[(ae·n_cart(k) + cart_index(tf))·s_k + m]`.
    if NF >= 1 {
        // Level 1 raises from the e-table (level 0); no has2 (k−2 < 0).
        for (fw, tf) in TRI1.iter().enumerate() {
            let j = lower_axis(*tf);
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = te[j] as f64 * inv_2pq;
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                for m in 0..=(NF - 1) {
                    let mut v = qcen[j] * ea[ae * sa + m] + wq[j] * ea[ae * sa + m + 1];
                    if has_cross {
                        v += cross_coef * ea[cs * sa + m + 1];
                    }
                    eb1[(ae * 3 + fw) * s1 + m] = v;
                }
            }
        }
    }
    if NF >= 2 {
        // Level 2: k−1 source eb1, k−2 source the e-table (level 0).
        for (fw, tf) in TRI2.iter().enumerate() {
            let j = lower_axis(*tf);
            let lf1 = cart_index(dec(*tf, j));
            let has2 = tf[j] >= 2;
            let coef2 = ((tf[j] - 1) as f64) * inv_2q;
            for ae in 0..n_e {
                let (te, _) = E_COMP[ae];
                let has_cross = te[j] >= 1;
                let cross_coef = te[j] as f64 * inv_2pq;
                let cs = if has_cross { addr(dec(te, j)) } else { 0 };
                for m in 0..=(NF - 2) {
                    let mut v = qcen[j] * eb1[(ae * 3 + lf1) * s1 + m]
                        + wq[j] * eb1[(ae * 3 + lf1) * s1 + m + 1];
                    if has2 {
                        v += coef2 * (ea[ae * sa + m] - p_over_pq * ea[ae * sa + m + 1]);
                    }
                    if has_cross {
                        v += cross_coef * eb1[(cs * 3 + lf1) * s1 + m + 1];
                    }
                    eb2[(ae * 6 + fw) * s2 + m] = v;
                }
            }
        }
    }
    if NF >= 3 {
        big_ket_degree(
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
        big_ket_degree(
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
        big_ket_degree(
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
        big_ket_degree(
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

/// One bra-ladder degree of [`vrr_big`]'s Phase A: raise every triple in `tri`
/// (a `TRI{2..7}` table) into the e-table `ea`, with `mtop = lt − degree` the
/// (compile-time) top `m`. Factored out so degrees 2..7 share one body; the same
/// expressions/order as `vrr_small`'s degree-2/3 blocks.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn big_bra_degree(
    tri: &[[usize; 3]],
    mtop: usize,
    sa: usize,
    pa: Vec3,
    wp: [f64; 3],
    q_over_pq: f64,
    inv_2p: f64,
    ea: &mut [f64],
) {
    for te in tri.iter() {
        let i = lower_axis(*te);
        let s1a = addr(dec(*te, i)); // source degree − 1
        let has2 = te[i] >= 2;
        let coef2 = ((te[i] - 1) as f64) * inv_2p;
        let s2a = if has2 { addr(dec(dec(*te, i), i)) } else { 0 };
        let dst = addr(*te) * sa;
        for m in 0..=mtop {
            let mut v = pa[i] * ea[s1a * sa + m] + wp[i] * ea[s1a * sa + m + 1];
            if has2 {
                v += coef2 * (ea[s2a * sa + m] - q_over_pq * ea[s2a * sa + m + 1]);
            }
            ea[dst + m] = v;
        }
    }
}

/// One ket-raise degree `k ≥ 3` of [`vrr_big`]'s Phase B: build f-level `k` (table
/// `tri = TRI{k}`) into `dst` from the k−1 level `src1` and (for `has2`) the k−2
/// level `src2`, then extract its `m = 0` row into `c_ef` at base `cbase =
/// tri_below(k)`. `nck/nck1/nck2` are `n_cart` of degrees k/k−1/k−2 and
/// `sk/sk1/sk2` their row strides. Same recurrence as `vrr_small`'s degree-3
/// block, generalized over the level. (Degrees 1 and 2 are inlined in `vrr_big`
/// because their k−2 source is the e-table, not an `eb` level.)
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn big_ket_degree(
    tri: &[[usize; 3]],
    mtop: usize,
    nck: usize,
    nck1: usize,
    nck2: usize,
    sk: usize,
    sk1: usize,
    sk2: usize,
    inv_2q: f64,
    inv_2pq: f64,
    p_over_pq: f64,
    qcen: Vec3,
    wq: [f64; 3],
    n_e: usize,
    src1: &[f64], // k−1 level
    src2: &[f64], // k−2 level
    dst: &mut [f64],
) {
    for (fw, tf) in tri.iter().enumerate() {
        let j = lower_axis(*tf);
        let f1 = dec(*tf, j);
        let lf1 = cart_index(f1); // f-component index in level k−1
        let has2 = tf[j] >= 2;
        let coef2 = ((tf[j] - 1) as f64) * inv_2q;
        let lf2 = if has2 { cart_index(dec(f1, j)) } else { 0 }; // level k−2
        for ae in 0..n_e {
            let (te, _) = E_COMP[ae];
            let has_cross = te[j] >= 1;
            let cross_coef = te[j] as f64 * inv_2pq;
            let cs = if has_cross { addr(dec(te, j)) } else { 0 };
            for m in 0..=mtop {
                let mut v = qcen[j] * src1[(ae * nck1 + lf1) * sk1 + m]
                    + wq[j] * src1[(ae * nck1 + lf1) * sk1 + m + 1];
                if has2 {
                    v += coef2
                        * (src2[(ae * nck2 + lf2) * sk2 + m]
                            - p_over_pq * src2[(ae * nck2 + lf2) * sk2 + m + 1]);
                }
                if has_cross {
                    v += cross_coef * src1[(cs * nck1 + lf1) * sk1 + m + 1];
                }
                dst[(ae * nck + fw) * sk + m] = v;
            }
        }
    }
}
