use super::{
    big_sizes, boys_array4, ensure_len_v4, n_addr, norm2, sub, ClassAcc4, IpAcc4, PrimPair,
    QuartetHeader4, ValueAcc4, MAX_L, V4,
};

/// Contract four shell quartets of the same VRR shape `(NE, NF)` with `ne` or
/// `nf` in `4..=6` in lockstep — the 4-lane counterpart of [`contract_class_big`]
/// (and the d/f extension of [`contract_class4`]). Per lane bit-identical to a
/// scalar [`vrr_big`] evaluation: every value is the scalar kernel's, widened to a
/// [`V4`] whose lanes never interact. The VRR tables live in the reused `big4`
/// arena slab (the [`vrr_big`] layout widened to `V4`), not on the stack.
#[allow(clippy::needless_range_loop)]
#[allow(clippy::too_many_arguments)]
pub(super) fn contract_class_big4<const NE: usize, const NF: usize>(
    bra_pairs: [&[PrimPair]; 4],
    ket_pairs: [&[PrimPair]; 4],
    c_ef: &mut [&mut [f64]; 4],
    big4: &mut Vec<V4>,
) {
    let mut acc = ValueAcc4 { values: c_ef };
    contract_class_big4_with::<NE, NF, _>(bra_pairs, ket_pairs, &mut acc, big4);
}

pub(super) fn contract_ip_class_big4<'b, const NE: usize, const NF: usize>(
    bra_pairs: [&[PrimPair]; 4],
    ket_pairs: [&[PrimPair]; 4],
    values: &mut [&'b mut [f64]; 4],
    a: &mut [&'b mut [f64]; 4],
    b: &mut [&'b mut [f64]; 4],
    big4: &mut Vec<V4>,
) {
    let mut acc = IpAcc4 { values, a, b };
    contract_class_big4_with::<NE, NF, _>(bra_pairs, ket_pairs, &mut acc, big4);
}

macro_rules! define_big4_driver {
    () => {
        pub(super) fn run<const NE: usize, const NF: usize, A: ClassAcc4>(
            bra_pairs: [&[PrimPair]; 4],
            ket_pairs: [&[PrimPair]; 4],
            acc: &mut A,
            big4: &mut Vec<V4>,
        ) {
            let lt = NE + NF;
            let n_bra = bra_pairs[0].len();
            let n_ket = ket_pairs[0].len();
            debug_assert!(bra_pairs.iter().all(|b| b.len() == n_bra));
            debug_assert!(ket_pairs.iter().all(|k| k.len() == n_ket));
            let (_sizes, total) = big_sizes::<NE, NF>();
            ensure_len_v4(big4, total);
            let buf = &mut big4[..total];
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
                        // The scalar header expressions of `contract_class_big`, verbatim,
                        // one lane per quartet (identical to `contract_class4`'s header).
                        let (p, pc) = (bra.zeta, bra.center);
                        let (q, qc) = (ket.zeta, ket.center);
                        let pq = p + q;
                        let rho = p * q / pq;
                        let pq_vec = sub(pc, qc);
                        hdr.t[lane] = rho * norm2(pq_vec);
                        let w = [
                            (p * pc[0] + q * qc[0]) / pq,
                            (p * pc[1] + q * qc[1]) / pq,
                            (p * pc[2] + q * qc[2]) / pq,
                        ];
                        let wp = sub(w, pc);
                        let wq = sub(w, qc);
                        for ax in 0..3 {
                            hdr.wp[ax][lane] = wp[ax];
                            hdr.wq[ax][lane] = wq[ax];
                            qcen[ax][lane] = ket.r1[ax];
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
                    vrr_big4::<NE, NF>(&pa, &qcen, inv_2p, inv_2q, &hdr, &fm, buf);
                    extract_vrr_big4::<NE, NF, _>(bras, hdr.scale, buf, acc);
                }
            }
        }
    };
}

mod ne0 {
    use super::{
        big_sizes, boys_array4, ensure_len_v4, extract_vrr_big4, norm2, sub, vrr_big4, ClassAcc4,
        PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_big4_driver!();
}
mod ne1 {
    use super::{
        big_sizes, boys_array4, ensure_len_v4, extract_vrr_big4, norm2, sub, vrr_big4, ClassAcc4,
        PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_big4_driver!();
}
mod ne2 {
    use super::{
        big_sizes, boys_array4, ensure_len_v4, extract_vrr_big4, norm2, sub, vrr_big4, ClassAcc4,
        PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_big4_driver!();
}
mod ne3 {
    use super::{
        big_sizes, boys_array4, ensure_len_v4, extract_vrr_big4, norm2, sub, vrr_big4, ClassAcc4,
        PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_big4_driver!();
}
mod ne4 {
    use super::{
        big_sizes, boys_array4, ensure_len_v4, extract_vrr_big4, norm2, sub, vrr_big4, ClassAcc4,
        PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_big4_driver!();
}
mod ne5 {
    use super::{
        big_sizes, boys_array4, ensure_len_v4, extract_vrr_big4, norm2, sub, vrr_big4, ClassAcc4,
        PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_big4_driver!();
}
mod ne6 {
    use super::{
        big_sizes, boys_array4, ensure_len_v4, extract_vrr_big4, norm2, sub, vrr_big4, ClassAcc4,
        PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_big4_driver!();
}
mod ne7 {
    use super::{
        big_sizes, boys_array4, ensure_len_v4, extract_vrr_big4, norm2, sub, vrr_big4, ClassAcc4,
        PrimPair, QuartetHeader4, MAX_L, V4,
    };
    define_big4_driver!();
}

#[inline(always)]
pub(super) fn contract_class_big4_with<const NE: usize, const NF: usize, A: ClassAcc4>(
    bra_pairs: [&[PrimPair]; 4],
    ket_pairs: [&[PrimPair]; 4],
    acc: &mut A,
    big4: &mut Vec<V4>,
) {
    if NE == 0 {
        ne0::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big4);
    } else if NE == 1 {
        ne1::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big4);
    } else if NE == 2 {
        ne2::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big4);
    } else if NE == 3 {
        ne3::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big4);
    } else if NE == 4 {
        ne4::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big4);
    } else if NE == 5 {
        ne5::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big4);
    } else if NE == 6 {
        ne6::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big4);
    } else if NE == 7 {
        ne7::run::<NE, NF, A>(bra_pairs, ket_pairs, acc, big4);
    } else {
        unreachable!();
    }
}

mod recurrence;

pub(super) use recurrence::big_bra_degree4;
pub(super) use recurrence::vrr_big4;

#[inline(always)]
fn extract_big4_level<A: ClassAcc4>(
    bras: [&PrimPair; 4],
    n_e: usize,
    n_f: usize,
    cbase: usize,
    nck: usize,
    stride: usize,
    scale: V4,
    src: &[V4],
    acc: &mut A,
) {
    for ae in 0..n_e {
        for fw in 0..nck {
            acc.add(
                bras,
                ae,
                cbase + fw,
                n_f,
                scale,
                src[(ae * nck + fw) * stride],
            );
        }
    }
}

/// Extract the completed cumulative VRR tables in the same degree/component order
/// as the former fused recurrence. Streamed sinks read only the final degree.
pub(super) fn extract_vrr_big4<const NE: usize, const NF: usize, A: ClassAcc4>(
    bras: [&PrimPair; 4],
    scale: V4,
    buf: &[V4],
    acc: &mut A,
) {
    let lt = NE + NF;
    let n_e = n_addr(NE);
    let n_f = n_addr(NF);
    let (sizes, _) = big_sizes::<NE, NF>();
    let (ea, r) = buf.split_at(sizes[0]);
    let (eb1, r) = r.split_at(sizes[1]);
    let (eb2, r) = r.split_at(sizes[2]);
    let (eb3, r) = r.split_at(sizes[3]);
    let (eb4, r) = r.split_at(sizes[4]);
    let (eb5, r) = r.split_at(sizes[5]);
    let (eb6, _) = r.split_at(sizes[6]);

    if !A::FINAL_DEGREE_ONLY || NF == 0 {
        extract_big4_level(bras, n_e, n_f, 0, 1, lt + 1, scale, ea, acc);
    }
    if NF >= 1 && (!A::FINAL_DEGREE_ONLY || NF == 1) {
        extract_big4_level(bras, n_e, n_f, 1, 3, lt, scale, eb1, acc);
    }
    if NF >= 2 && (!A::FINAL_DEGREE_ONLY || NF == 2) {
        extract_big4_level(bras, n_e, n_f, 4, 6, lt - 1, scale, eb2, acc);
    }
    if NF >= 3 && (!A::FINAL_DEGREE_ONLY || NF == 3) {
        extract_big4_level(bras, n_e, n_f, 10, 10, lt - 2, scale, eb3, acc);
    }
    if NF >= 4 && (!A::FINAL_DEGREE_ONLY || NF == 4) {
        extract_big4_level(bras, n_e, n_f, 20, 15, lt - 3, scale, eb4, acc);
    }
    if NF >= 5 && (!A::FINAL_DEGREE_ONLY || NF == 5) {
        extract_big4_level(bras, n_e, n_f, 35, 21, lt - 4, scale, eb5, acc);
    }
    if NF >= 6 && (!A::FINAL_DEGREE_ONLY || NF == 6) {
        extract_big4_level(bras, n_e, n_f, 56, 28, lt - 5, scale, eb6, acc);
    }
}
